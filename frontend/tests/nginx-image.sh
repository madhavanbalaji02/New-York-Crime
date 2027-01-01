#!/usr/bin/env bash
# The assertions are strings run by check() (eval), which shellcheck cannot follow.
# shellcheck disable=SC2034
# Starts the production frontend image the way the VM does and checks its nginx, with
# ORIGIN_SECRET unset and with a fake 48-character secret. The 2026-12-17 rollout failed only
# when the secret was set (docs/incidents/2026-12-17-origin-nginx-startup.md), so every
# frontend image is checked both ways.
# With the secret it also checks the chat rate limits: the per-visitor 429 (exactly one
# Retry-After: 60, JSON body, security headers) and the 503 past 24 open streams
# (Retry-After: 30).
#
#   bash tests/nginx-image.sh <image>        # e.g. nyc-crime-frontend:ci
#
# The image's own entrypoint scripts run (they write /etc/nginx/edge-secret.conf). The
# backend and chat containers are replaced by tests/nginx/upstream.py on a private Docker
# network: nothing here contacts production, and nothing needs a repository secret. The fake
# secret is generated per run and never printed.
set -euo pipefail

IMG=${1:?usage: tests/nginx-image.sh <image>}
HERE=$(cd "$(dirname "$0")" && pwd)
STUB_IMG=python:3.12-alpine
RUN=nginx-image-test-$$
NET=$RUN
FAKE=$(openssl rand -hex 24)    # 48 characters, the shape the entrypoint accepts
WRONG=$(openssl rand -hex 24)
[ "${#FAKE}" -eq 48 ] || { echo "could not make a 48-character test secret"; exit 2; }
[ -n "${GITHUB_ACTIONS:-}" ] && echo "::add-mask::$FAKE"

failures=0
SITE_CSP=$(sed -n 's/^add_header Content-Security-Policy "\(.*\)" always;$/\1/p' "$HERE/../nginx-security-headers.conf")
[ -n "$SITE_CSP" ] || { echo "could not read the CSP from nginx-security-headers.conf"; exit 2; }
pass() { echo "  ok   $1"; }
fail() { echo "  FAIL $1"; failures=$((failures + 1)); }
check() { if eval "$2"; then pass "$1"; else fail "$1"; fi; }
redact() { sed -e "s/$FAKE/<fake-secret>/g"; }
# grep reads here-strings, never a pipe: under pipefail an early `grep -q` exit could turn a
# match into a failure, and a negated check into a false pass.
has_no_secret() { ! grep -qF "$FAKE" <<<"$1"; }

cleanup() {
    docker rm -f "$RUN-backend" "$RUN-rag" "$RUN-fe-unset" "$RUN-fe-secret" >/dev/null 2>&1 || true
    docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# docker run with or without the secret. It goes through the environment (-e NAME), not argv.
drun() {
    if [ "$MODE" = secret ]; then
        ORIGIN_SECRET="$FAKE" docker run -e ORIGIN_SECRET "$@"
    else
        docker run "$@"
    fi
}

# Stand-ins for nyc_crime_backend and nyc_crime_rag. nginx resolves the backend at startup.
docker network create "$NET" >/dev/null
for svc in backend rag; do
    docker run -d --name "$RUN-$svc" --network "$NET" --network-alias "nyc_crime_$svc" \
        -v "$HERE/nginx/upstream.py:/upstream.py:ro" "$STUB_IMG" python /upstream.py >/dev/null
done

# Prints one `location <name> { ... }` block of an nginx -T dump.
location_block() {
    printf '%s\n' "$2" | awk -v want="location $1 {" '
        index($0, want) == 1 || index($0, "    " want) == 1 { on = 1 }
        on { print; if ($0 ~ /^[[:space:]]*}[[:space:]]*$/) exit }'
}

code() { curl -s -m 10 -o /dev/null -w '%{http_code}' "$@"; }
count_header() { curl -s -m 10 -I "$2" | grep -ciE "^$1:" || true; }

# Static files, pages and stale build files (src/shell/chunkRecovery.ts), on one port:
#   static_checks <label> <base url> [curl options, e.g. the origin secret]
# Existing hashed JS and CSS are 200 and immutable. A JS chunk or CSS file of an older build
# (names that no build produced) is the same answer as the Cloudflare Worker: 404, text/plain,
# no-store, nosniff, never index.html. Every canonical page is its own prerendered HTML,
# revalidated (no-cache); an unknown path is the app (its noindex "not found"), also no-cache.
PAGES=(/ /forecasts /analytics /area /chat /subway /shootings /architecture /case-study)
static_checks() {
    local label=$1 base=$2 hh body p canon
    shift 2
    local opt=("$@")
    for kind in js css; do
        local f
        f=$(docker exec "$fe" sh -c "cd /usr/share/nginx/html && ls assets/*.$kind | head -n1" 2>/dev/null || true)
        hh=$(curl -s -m 10 -o /dev/null -D - ${opt[@]+"${opt[@]}"} "$base/$f" | tr -d '\r' || true)
        if [ "$kind" = js ]; then
            check "$label: existing JS /$f is 200 JavaScript" '[ -n "$f" ] && head -n1 <<<"$hh" | grep -q " 200" && grep -qiE "^content-type: (application|text)/javascript" <<<"$hh"'
        else
            check "$label: existing CSS /$f is 200 text/css" '[ -n "$f" ] && head -n1 <<<"$hh" | grep -q " 200" && grep -qi "^content-type: text/css" <<<"$hh"'
        fi
        check "$label: existing $kind is immutable, exactly one Cache-Control" '[ "$(grep -ci "^cache-control:" <<<"$hh")" = 1 ] && grep -qix "cache-control: public, max-age=31536000, immutable" <<<"$hh"'
    done
    lazy=$(docker exec "$fe" sh -c 'cd /usr/share/nginx/html && ls assets/vega-interpreter-*.js | head -n1' 2>/dev/null || true)
    hh=$(curl -s -m 10 -o /dev/null -D - ${opt[@]+"${opt[@]}"} "$base/$lazy" | tr -d '\r' || true)
    check "$label: lazy chunk /$lazy is 200 JavaScript, immutable" 'head -n1 <<<"$hh" | grep -q " 200" && grep -qiE "^content-type: (application|text)/javascript" <<<"$hh" && grep -qix "cache-control: public, max-age=31536000, immutable" <<<"$hh"'
    for missing in /assets/vega-interpreter-BLkMPUUV.js /assets/index-zzzzzzzz.js /assets/index-zzzzzzzz.css /assets/no-such-dir/x.js /assets/; do
        for mode in script style navigate; do
            hh=$(curl -s -m 10 -D - ${opt[@]+"${opt[@]}"} -H "Sec-Fetch-Dest: $mode" "$base$missing" | tr -d '\r' || true)
            body=$(sed -e '1,/^$/d' <<<"$hh")
            check "$label: missing $missing ($mode) is 404 text/plain, no-store, not the app" \
                'head -n1 <<<"$hh" | grep -q " 404" && grep -qix "content-type: text/plain; charset=utf-8" <<<"$hh" && [ "$(grep -ci "^cache-control:" <<<"$hh")" = 1 ] && grep -qix "cache-control: no-store" <<<"$hh" && [ "$body" = "Not found" ] && ! grep -qiE "<html|<div id=\"root\"" <<<"$body"'
        done
        hh=$(curl -s -m 10 -D - ${opt[@]+"${opt[@]}"} "$base$missing" | tr -d '\r' || true)
        for h in strict-transport-security content-security-policy x-frame-options x-content-type-options referrer-policy permissions-policy cross-origin-opener-policy; do
            check "$label: missing $missing sends $h exactly once" '[ "$(grep -ciE "^$h:" <<<"$hh")" = 1 ]'
        done
        check "$label: missing $missing is nosniff" 'grep -qix "x-content-type-options: nosniff" <<<"$hh"'
        check "$label: missing $missing keeps the site CSP" 'grep -qixF "content-security-policy: $SITE_CSP" <<<"$hh"'
    done
    for p in "${PAGES[@]}"; do
        hh=$(curl -s -m 10 -D - ${opt[@]+"${opt[@]}"} "$base$p" | tr -d '\r' || true)
        canon="https://nyccrime.fyi$p"
        [ "$p" = / ] && canon=https://nyccrime.fyi/
        check "$label: page $p is 200 HTML, no-cache, its own canonical" \
            'head -n1 <<<"$hh" | grep -q " 200" && grep -qi "^content-type: text/html" <<<"$hh" && [ "$(grep -ci "^cache-control:" <<<"$hh")" = 1 ] && grep -qix "cache-control: no-cache" <<<"$hh" && grep -qF "<link rel=\"canonical\" href=\"$canon\"" <<<"$hh" && grep -qF "<div id=\"root\"" <<<"$hh"'
        check "$label: page $p keeps the site CSP" 'grep -qixF "content-security-policy: $SITE_CSP" <<<"$hh"'
    done
    hh=$(curl -s -m 10 -D - ${opt[@]+"${opt[@]}"} "$base/no-such-page" | tr -d '\r' || true)
    check "$label: unknown route /no-such-page is the app (200 HTML, no-cache), for its noindex not-found" \
        'head -n1 <<<"$hh" | grep -q " 200" && grep -qi "^content-type: text/html" <<<"$hh" && grep -qix "cache-control: no-cache" <<<"$hh" && grep -qF "<div id=\"root\"" <<<"$hh"'
    hh=$(curl -s -m 10 -o /dev/null -D - ${opt[@]+"${opt[@]}"} "$base/forecast" | tr -d '\r' || true)
    check "$label: /forecast is a 301 to /forecasts" 'head -n1 <<<"$hh" | grep -q " 301" && grep -qix "location: /forecasts" <<<"$hh"'
}

for MODE in unset secret; do
    echo "== ORIGIN_SECRET $MODE"

    # 1. nginx -t after the entrypoint scripts ran
    t_out=$(drun --rm --network "$NET" "$IMG" nginx -t 2>&1) && t_rc=0 || t_rc=$?
    check "nginx -t exits 0" '[ "$t_rc" -eq 0 ]'
    check "nginx -t reports success" 'grep -q "test is successful" <<<"$t_out"'
    check "nginx -t output holds no secret" 'has_no_secret "$t_out"'
    [ "$t_rc" -eq 0 ] || printf '%s\n' "$t_out" | redact | tail -5

    # 2. The expanded configuration (nginx -T): never printed, since in secret mode it holds the map
    full=$(drun --rm --network "$NET" "$IMG" nginx -T 2>/dev/null) || true
    code_only=$(printf '%s\n' "$full" | sed -e 's/#.*$//')
    n_bucket=$(printf '%s\n' "$code_only" | grep -cE '^[[:space:]]*map_hash_bucket_size[[:space:]]' || true)
    check "map_hash_bucket_size appears exactly once (found $n_bucket)" '[ "$n_bucket" -eq 1 ]'
    bucket_line=$(printf '%s\n' "$code_only" | grep -nE '^[[:space:]]*map_hash_bucket_size[[:space:]]' | head -n1 | cut -d: -f1 || true)
    map_line=$(printf '%s\n' "$code_only" | grep -nE '^[[:space:]]*map[[:space:]]' | head -n1 | cut -d: -f1 || true)
    check "map_hash_bucket_size comes before the first map" '[ -n "$bucket_line" ] && [ -n "$map_line" ] && [ "$bucket_line" -lt "$map_line" ]'
    check "map \$http_x_origin_secret \$edge_ok exists" 'grep -qE "^[[:space:]]*map \\\$http_x_origin_secret \\\$edge_ok \{" <<<"$code_only"'
    check "map \$request_uri \$chat_all exists" 'grep -qE "^[[:space:]]*map \\\$request_uri \\\$chat_all \{" <<<"$code_only"'
    for f in /etc/nginx/nginx.conf /etc/nginx/conf.d/default.conf /etc/nginx/edge-secret.conf \
             /etc/nginx/nyc-site.conf /etc/nginx/nyc-security-headers.conf; do
        check "include loaded: $f" 'grep -qF "# configuration file $f:" <<<"$full"'
    done
    edge=$(printf '%s\n' "$full" | awk '/^# configuration file \/etc\/nginx\/edge-secret.conf:/{on=1; next} /^# configuration file /{on=0} on')
    edge_extra=$(sed -e 's/#.*$//' <<<"$edge" | grep -vE '^[[:space:]]*$' \
        | grep -vE '^[[:space:]]*(map \$http_x_origin_secret \$edge_ok \{|default 0;|"[A-Za-z0-9_-]+" 1;|\})[[:space:]]*$' || true)
    check "edge-secret.conf holds only the edge_ok map" '[ -n "$edge" ] && [ -z "$edge_extra" ]'
    n_secret=$(printf '%s\n' "$full" | grep -cF "$FAKE" || true)
    edge_secret=$(printf '%s\n' "$edge" | grep -cF "$FAKE" || true)
    if [ "$MODE" = secret ]; then
        check "the secret is in the edge_ok map and nowhere else in the config" '[ "$n_secret" -eq 1 ] && [ "$edge_secret" -eq 1 ]'
    else
        check "without a secret, the edge_ok map has only default 0" '[ "$n_secret" -eq 0 ] && [ -n "$edge" ] && ! grep -qE "\" 1;" <<<"$edge"'
    fi
    chat=$(location_block "= /rag-api/chat" "$full")
    rag=$(location_block "/rag-api/" "$full")
    for d in "proxy_http_version 1.1;" "proxy_buffering off;" "proxy_cache off;" "gzip off;" "proxy_read_timeout 300s;" \
             "limit_req zone=chat_global burst=20 nodelay;" "limit_conn chat_streams 24;"; do
        check "/rag-api/chat has: $d" 'grep -qF "$d" <<<"$chat"'
    done
    filters=$(location_block "^~ /rag-api/filters/" "$full")
    for d in "limit_req zone=filters burst=30 nodelay;" "limit_conn chat_streams 24;" "proxy_buffering off;" "proxy_cache off;"; do
        check "/rag-api/filters/ has: $d" 'grep -qF "$d" <<<"$filters"'
    done
    check "/rag-api/ streams unbuffered" 'grep -qF "proxy_buffering off;" <<<"$rag"'

    # 3. The container starts and stays up
    fe=$RUN-fe-$MODE
    drun -d --name "$fe" --network "$NET" -p 127.0.0.1::80 -p 127.0.0.1::8081 "$IMG" >/dev/null
    sleep 3
    state=$(docker inspect -f '{{.State.Running}} {{.RestartCount}}' "$fe" || true)
    check "nginx is running (state: $state)" '[ "$state" = "true 0" ]'
    P80=$(docker port "$fe" 80/tcp 2>/dev/null | head -n1 || true)
    P81=$(docker port "$fe" 8081/tcp 2>/dev/null | head -n1 || true)
    asset=$(docker exec "$fe" sh -c 'cd /usr/share/nginx/html && ls assets/*.js | head -n1' 2>/dev/null || true)

    # 4. Requests to the local port (80): the site, the API and chat behind the stand-ins
    check "port 80: / is 200" '[ "$(code "http://$P80/")" = 200 ]'
    check "port 80: /chat is 200" '[ "$(code "http://$P80/chat")" = 200 ]'
    check "port 80: /$asset is 200" '[ "$(code "http://$P80/$asset")" = 200 ]'
    static_checks "port 80" "http://$P80"
    for p in / /analytics /chat /index.html /no-such-page; do
        check "port 80: $p is no-cache" '[ "$(curl -s -m 10 -I "http://$P80$p" | tr -d "\r" | grep -i "^cache-control:" | cut -d" " -f2-)" = no-cache ]'
    done
    # Prerendered routes, the old /forecast address, robots.txt and sitemap.xml
    fc=$(curl -s -m 10 "http://$P80/forecasts" || true)
    check "port 80: /forecasts serves its own title" 'grep -qF "<title>NYC Crime Forecasts with Uncertainty | NYC Crime</title>" <<<"$fc"'
    check "port 80: /forecasts has its canonical URL" 'grep -qF "<link rel=\"canonical\" href=\"https://nyccrime.fyi/forecasts\"" <<<"$fc"'
    fh=$(curl -s -m 10 -I "http://$P80/forecast" | tr -d '\r' || true)
    check "port 80: /forecast is a 301 to /forecasts" 'head -n1 <<<"$fh" | grep -q " 301" && grep -qix "location: /forecasts" <<<"$fh"'
    check "port 80: the redirect sends the security headers" 'grep -qi "^content-security-policy:" <<<"$fh"'
    rh=$(curl -s -m 10 -D - "http://$P80/robots.txt" | tr -d '\r' || true)
    check "port 80: robots.txt is text/plain" 'grep -qi "^content-type: text/plain" <<<"$rh"'
    check "port 80: robots.txt names the sitemap" 'grep -qx "Sitemap: https://nyccrime.fyi/sitemap.xml" <<<"$rh"'
    sh_=$(curl -s -m 10 -D - "http://$P80/sitemap.xml" | tr -d '\r' || true)
    check "port 80: sitemap.xml is XML, not the app" 'grep -qiE "^content-type: (text|application)/xml" <<<"$sh_" && grep -qF "<urlset" <<<"$sh_" && ! grep -qF "<div id=\"root\"" <<<"$sh_"'
    check "port 80: an unknown path still loads the app (200)" '[ "$(code "http://$P80/no-such-page")" = 200 ]'
    for h in strict-transport-security content-security-policy x-frame-options x-content-type-options referrer-policy permissions-policy; do
        check "port 80: $h sent exactly once on /forecasts" '[ "$(count_header "$h" "http://$P80/forecasts")" = 1 ]'
    done
    check "port 80: /api/stats/summary reaches the backend (200)" '[ "$(code "http://$P80/api/stats/summary")" = 200 ]'
    for h in strict-transport-security content-security-policy x-frame-options x-content-type-options referrer-policy permissions-policy; do
        check "port 80: $h sent exactly once on /" '[ "$(count_header "$h" "http://$P80/")" = 1 ]'
    done
    head80=$(curl -s -m 10 -I "http://$P80/" | tr -d '\r' || true)
    check "port 80: HSTS is the staged value" 'grep -qx "Strict-Transport-Security: max-age=86400; includeSubDomains" <<<"$head80"'

    # 5. The Cloudflare port (8081): only requests with the right secret
    check "port 8081: no secret is 403" '[ "$(code "http://$P81/api/stats/summary")" = 403 ]'
    check "port 8081: a wrong secret is 403" '[ "$(code -H "X-Origin-Secret: $WRONG" "http://$P81/api/stats/summary")" = 403 ]'
    if [ "$MODE" = secret ]; then
        ok=(-H "X-Origin-Secret: $FAKE")
        check "port 8081: the right secret reaches the API (200)" '[ "$(code "${ok[@]}" "http://$P81/api/stats/summary")" = 200 ]'
        check "port 8081: the right secret, / is 200" '[ "$(code "${ok[@]}" "http://$P81/")" = 200 ]'
        check "port 8081: the right secret, /chat is 200" '[ "$(code "${ok[@]}" "http://$P81/chat")" = 200 ]'
        check "port 8081: the right secret, /$asset is 200" '[ "$(code "${ok[@]}" "http://$P81/$asset")" = 200 ]'
        check "port 8081: the right secret, /rag-api/health is 200" '[ "$(code "${ok[@]}" "http://$P81/rag-api/health")" = 200 ]'
        static_checks "port 8081" "http://$P81" "${ok[@]}"
        check "port 8081: no secret, a missing asset is still 403" '[ "$(code "http://$P81/assets/index-zzzzzzzz.js")" = 403 ]'
        check "port 8081: HSTS sent exactly once" '[ "$(curl -s -m 10 -I "${ok[@]}" "http://$P81/" | grep -ciE "^strict-transport-security:" || true)" = 1 ]'
        sse_url=http://$P81/rag-api/chat
        sse_secret=$FAKE
    else
        check "port 8081: even a well-formed secret is 403 when none is configured" '[ "$(code -H "X-Origin-Secret: $FAKE" "http://$P81/api/stats/summary")" = 403 ]'
        sse_url=http://$P80/rag-api/chat
        sse_secret=
    fi

    # 6. A chat answer streams through nginx to its end. The stand-in sends 4 events about 0.3 s
    #    apart; if nginx buffered the body, the first event would arrive with the last.
    sse_code=; sse_type=; sse_tokens=; sse_done=; sse_first=0; sse_last=0
    read -r sse_code sse_type sse_tokens sse_done sse_first sse_last <<<"$(
        PROBE_ORIGIN_SECRET="$sse_secret" python3 "$HERE/nginx/sse_probe.py" "$sse_url" 2>&1 | redact | tail -n1 || true)" || true
    check "chat stream: 200 text/event-stream" '[ "$sse_code" = 200 ] && [ "$sse_type" = text/event-stream ]'
    check "chat stream: all 3 tokens and the done event arrive" '[ "$sse_tokens" = 3 ] && [ "$sse_done" = 1 ]'
    check "chat stream: events arrive as sent (first ${sse_first}s, done ${sse_last}s)" \
        'awk -v f="$sse_first" -v t="$sse_last" "BEGIN { exit !(f < 0.3 && t - f >= 0.6) }"'

    # 7. Rate limits (secret mode only: once is enough, and it takes ~10 s). Port 80 trusts
    #    X-Forwarded-For from Docker's networks, so each test visitor gets its own address and
    #    the per-visitor limit is isolated from the requests above.
    if [ "$MODE" = secret ]; then
        rl_dir=$(mktemp -d)
        chat_post() {  # chat_post <visitor ip> <file prefix> [query]: headers to .h, body to .b
            curl -s -m 40 -D "$rl_dir/$2.h" -o "$rl_dir/$2.b" -X POST -H "X-Forwarded-For: $1" \
                -H 'Content-Type: application/json' -d '{}' "http://$P80/rag-api/chat${3:-}" || true
            tr -d '\r' < "$rl_dir/$2.h" > "$rl_dir/$2.hh"
        }
        status_of() { head -n1 "$rl_dir/$1.hh" | cut -d' ' -f2; }
        hcount() { grep -ciE "^$2:" "$rl_dir/$1.hh" || true; }
        limited=
        for i in 1 2 3 4 5 6 7 8; do
            chat_post 198.51.100.10 "v$i"
            if [ "$(status_of "v$i")" = 429 ]; then limited=v$i; break; fi
        done
        check "429: the per-visitor limit answers 429 within 7 requests (at ${limited:-none})" \
            '[ -n "$limited" ] && [ "${limited#v}" -le 7 ]'
        limited=${limited:-v8}
        LIMITED_BODY='{"detail": "You have asked several questions in a short time. Please wait a minute and try again."}'
        check "429: JSON content type" 'grep -qix "content-type: application/json" "$rl_dir/$limited.hh"'
        check "429: the expected JSON body" '[ "$(cat "$rl_dir/$limited.b")" = "$LIMITED_BODY" ]'
        check "429: exactly one Retry-After, 60 (found $(hcount "$limited" retry-after))" \
            '[ "$(hcount "$limited" retry-after)" = 1 ] && grep -qix "retry-after: 60" "$rl_dir/$limited.hh"'
        for h in strict-transport-security content-security-policy x-frame-options x-content-type-options referrer-policy permissions-policy; do
            check "429: $h exactly once" '[ "$(hcount "$limited" "$h")" = 1 ]'
        done
        check "a normal chat stream (before the limit) has no Retry-After" \
            '[ "$(status_of v1)" = 200 ] && grep -qi "^content-type: text/event-stream" "$rl_dir/v1.hh" && [ "$(hcount v1 retry-after)" = 0 ]'
        chat_post 198.51.100.11 other
        check "another visitor is not limited (isolated per address)" '[ "$(status_of other)" = 200 ] && [ "$(hcount other retry-after)" = 0 ]'
        api_h=$(curl -s -m 10 -D - -o /dev/null "http://$P80/api/stats/summary" | tr -d '\r' || true)
        check "other API responses have no Retry-After" '! grep -qi "^retry-after:" <<<"$api_h"'

        # 503: more than 24 open answer streams (limit_conn chat_streams) site-wide. Held
        # streams from distinct visitors, started as fast as the site-wide rate allows.
        busy=; pids=()
        for i in $(seq 1 60); do
            ( chat_post "198.51.100.$((100 + i))" "c$i" "?hold=25" ) &
            pids+=("$!")
            sleep 0.5
            busy=$(grep -lE "^HTTP/[0-9.]+ 503" "$rl_dir"/c*.hh 2>/dev/null | head -n1 || true)
            [ -n "$busy" ] && break
        done
        check "503: more than 24 simultaneous streams are refused with 503" '[ -n "$busy" ]'
        if [ -n "$busy" ]; then
            b=$(basename "$busy" .hh)
            check "503: exactly one Retry-After, 30" '[ "$(hcount "$b" retry-after)" = 1 ] && grep -qix "retry-after: 30" "$rl_dir/$b.hh"'
            check "503: JSON body with retry_after 30" 'grep -q "\"retry_after\": 30" "$rl_dir/$b.b"'
        fi
        kill "${pids[@]}" 2>/dev/null || true
        wait 2>/dev/null || true
        rm -rf "$rl_dir"
    fi

    # 8. Still up after the requests, and nothing fatal or secret in its log
    state=$(docker inspect -f '{{.State.Running}} {{.RestartCount}}' "$fe" || true)
    check "nginx still running after the requests (state: $state)" '[ "$state" = "true 0" ]'
    logs=$(docker logs "$fe" 2>&1)
    check "container log has no [emerg]" '! grep -q "\[emerg\]" <<<"$logs"'
    check "container log holds no secret" 'has_no_secret "$logs"'
    docker rm -f "$fe" >/dev/null
done

echo
if [ "$failures" -eq 0 ]; then
    echo "nginx image checks passed (with and without ORIGIN_SECRET)"
else
    echo "nginx image checks: $failures failed"
    exit 1
fi
