#!/bin/sh
# Writes the map nginx.conf uses to accept requests from the Cloudflare Worker: $edge_ok is 1
# only when X-Origin-Secret equals ORIGIN_SECRET. With no usable secret every request to the
# Cloudflare port is refused.
set -eu
out=/etc/nginx/edge-secret.conf
secret="${ORIGIN_SECRET:-}"
if [ "${#secret}" -ge 32 ] && [ "${#secret}" -le 128 ] && printf '%s' "$secret" | grep -Eq '^[A-Za-z0-9_-]+$'; then
    # Only the map that depends on the secret. Its bucket size (map_hash_bucket_size) is set once,
    # statically, in nginx.conf: nginx refuses it here, after nginx.conf has declared a map.
    printf 'map $http_x_origin_secret $edge_ok {\n    default 0;\n    "%s" 1;\n}\n' "$secret" > "$out"
else
    [ -n "$secret" ] && echo "$0: ORIGIN_SECRET must be 32-128 letters, digits, - or _; Cloudflare port disabled" >&2
    printf 'map $http_x_origin_secret $edge_ok {\n    default 0;\n}\n' > "$out"
fi
