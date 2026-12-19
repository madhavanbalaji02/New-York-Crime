#!/usr/bin/env bash
# The Worker and Workers Static Assets as Cloudflare runs them (wrangler dev, workerd, local
# only: nothing is deployed and no account is used), serving the real build from dist/ with
# public/_headers and the asset settings in wrangler.jsonc.
#
# One real hashed chunk that the build references (the Vega expression interpreter, loaded
# lazily by chat charts) is deleted from a copy of dist/, as a deploy deletes an older
# build's files. A tab opened before that deploy still asks for it, and must get a 404 that
# is never cached and never the app (src/shell/chunkRecovery.ts then recovers).
#
#   npm run build && bash tests/worker-assets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
WRANGLER_VERSION=4.176.0
PORT=${PORT:-8799}
export WRANGLER_SEND_METRICS=false

[ -d dist/assets ] || { echo "run npm run build first" >&2; exit 1; }
TMP=$(mktemp -d)
cleanup() {
    [ -n "${WPID:-}" ] && kill "$WPID" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT

cp -R dist "$TMP/site"
gone=$(cd "$TMP/site" && ls assets/vega-interpreter-*.js | head -n1)
kept=$(cd "$TMP/site" && ls assets/index-*.js | head -n1)
grep -rqF "${gone#assets/}" "$TMP/site/assets" || { echo "the build does not reference $gone" >&2; exit 1; }
rm "$TMP/site/$gone"

# wrangler.jsonc with the copy as the assets directory (routes and custom domains left out).
node -e '
const fs = require("fs")
const c = JSON.parse(fs.readFileSync("wrangler.jsonc", "utf8").replace(/^\s*\/\/.*$/gm, ""))
const out = { name: c.name, main: require("path").resolve(c.main), compatibility_date: c.compatibility_date,
  assets: { ...c.assets, directory: process.argv[1] } }
fs.writeFileSync(process.argv[2], JSON.stringify(out, null, 2))
' "$TMP/site" "$TMP/wrangler.json"

npx --yes "wrangler@$WRANGLER_VERSION" dev -c "$TMP/wrangler.json" --ip 127.0.0.1 --port "$PORT" \
    --var ORIGIN_URL:http://127.0.0.1:9 >"$TMP/wrangler.log" 2>&1 &
WPID=$!
for _ in $(seq 60); do curl -sf -o /dev/null "http://127.0.0.1:$PORT/robots.txt" && break; sleep 1; done

pass=0; failed=0
check() {
    if eval "$2"; then pass=$((pass + 1)); echo "  ok   $1"; else failed=$((failed + 1)); echo "  FAIL $1"; fi
}
get() { curl -s -m 10 -D "$TMP/h" -o "$TMP/b" "$@" "http://127.0.0.1:$PORT$path"; tr -d '\r' <"$TMP/h" >"$TMP/hh"; }
status() { head -n1 "$TMP/hh" | awk '{print $2}'; }
header() { grep -i "^$1:" "$TMP/hh" | head -n1 | cut -d' ' -f2-; }
count() { grep -ci "^$1:" "$TMP/hh" || true; }

echo "== deleted chunk /$gone"
for mode in "script cors" "document navigate" "empty cors"; do
    set -- $mode
    path=/$gone get -H "Sec-Fetch-Dest: $1" -H "Sec-Fetch-Mode: $2"
    check "($1/$2) 404" '[ "$(status)" = 404 ]'
    check "($1/$2) Cache-Control: no-store" '[ "$(header cache-control)" = no-store ]'
    check "($1/$2) plain text, not JavaScript or HTML" '[[ "$(header content-type)" == text/plain* ]]'
    check "($1/$2) not the app" '! grep -qF "<div id=\"root\"" "$TMP/b"'
    check "($1/$2) nosniff" '[ "$(header x-content-type-options)" = nosniff ]'
done

echo "== existing chunk /$kept"
path=/$kept get
check "200" '[ "$(status)" = 200 ]'
check "JavaScript" '[[ "$(header content-type)" == text/javascript* || "$(header content-type)" == application/javascript* ]]'
check "immutable for a year" '[ "$(header cache-control)" = "public, max-age=31536000, immutable" ]'

csp=$(grep -m1 '^  Content-Security-Policy:' public/_headers | cut -d' ' -f4-)
echo "== documents"
for path in / /analytics /chat /case-study /no-such-page /area/precinct/75; do
    get
    check "$path 200 text/html" '[ "$(status)" = 200 ] && [[ "$(header content-type)" == text/html* ]]'
    check "$path no-cache" '[ "$(header cache-control)" = no-cache ]'
    check "$path is the app" 'grep -qF "<div id=\"root\"" "$TMP/b"'
    for h in content-security-policy strict-transport-security x-frame-options x-content-type-options referrer-policy permissions-policy cross-origin-opener-policy; do
        check "$path $h exactly once" '[ "$(count $h)" = 1 ]'
    done
    check "$path CSP unchanged" '[ "$(header content-security-policy)" = "$csp" ]'
done
path=/analytics get
check "/analytics is its prerendered page" 'grep -qF "<link rel=\"canonical\" href=\"https://nyccrime.fyi/analytics\"" "$TMP/b"'
for path in /robots.txt /sitemap.xml /theme-init.js; do
    get
    check "$path 200 no-cache" '[ "$(status)" = 200 ] && [ "$(header cache-control)" = no-cache ]'
done
path=/forecast get
check "/forecast is a 301 to /forecasts" '[ "$(status)" = 301 ] && [ "$(header location)" = /forecasts ]'

echo "worker assets: $pass ok, $failed failed"
[ "$failed" = 0 ]
