# 2026-12-17: origin nginx failed to start during the PR #21 rollout

| | |
|---|---|
| Duration | about 21:49:33 – 21:50:10 UTC (35–40 seconds) |
| Impact | The origin (VM 101) was unavailable. Requests to `/api` and `/rag-api` through the Worker could not reach it in that window. Static pages are served by the Cloudflare Worker and did not depend on the origin. Public errors were not measured during the window |
| Component | Origin frontend nginx (`nyc_crime_frontend`, the container the Cloudflare Tunnel reaches) |
| Data | None. No database, migration or persistent-volume change; the volume list before and after was identical |
| Status | Resolved by rollback. The VM runs the previous release (273b27c); the PR #21 Worker stays live, since it works with the previous origin |

## Timeline (UTC)

| Time | Event |
|---|---|
| 21:45 | PR #21 merged (c366dd9). CI on `main` and the Worker deploy succeed |
| 21:48:38 | VM 101: four images built; `docker compose up -d --timeout 45` starts |
| 21:49:33 | The new frontend container starts and nginx exits at once; Docker restarts it in a loop |
| 21:49:37–21:49:55 | Detected right after `up -d` returned: `docker compose ps` shows the frontend `Restarting (1)`; its log shows the error below |
| 21:49:57 | Rollback started (the runbook's step 7: previous commit, `:rollback` images, `up -d --no-build --timeout 45`) |
| 21:50:10 | Previous containers running; backend, chat, API through nginx and the public site answer normally |

## Root cause

```
nginx: [emerg] "map_hash_bucket_size" directive is duplicate in /etc/nginx/edge-secret.conf:1
```

- At container start, `frontend/docker/40-edge-secret.sh` writes `/etc/nginx/edge-secret.conf`.
- When `ORIGIN_SECRET` is set, that file began with `map_hash_bucket_size 256;`, followed by the
  map that checks the secret.
- PR #21 added a `map` (the chat rate limit's `$chat_all`) to `frontend/nginx.conf`, above the
  line that includes the generated file.
- nginx sets the map bucket size when it reads the first `map`, so a later
  `map_hash_bucket_size` counts as a second setting and nginx refuses to start.
- Without `ORIGIN_SECRET`, the script writes no such directive, and nginx starts.

## Why CI missed it

Every check of the frontend image ran without `ORIGIN_SECRET`:

- The CI compose job only renders the configuration.
- The release preflight started the image locally with no secret.
- The secret exists only on the VM and in the Worker.

The code path that failed was never executed before production.

## Response

The rollback followed the committed runbook:

- The failed release's images were tagged `:pr21` and kept.
- The previous images (`:rollback`) and the previous commit were restored.
- The Proxmox snapshot and the database dump were not needed.

The Worker was not rolled back. The public site was checked through it: `/`, `/chat`,
`/api/stats/summary` and `/rag-api/health` returned 200, and the origin without its secret
returned 403.

## Corrective action

- `map_hash_bucket_size 256;` is declared once, statically, at the top of
  `frontend/nginx.conf`, before any `map`.
- The entrypoint script now writes only the map that depends on the secret.

## Prevention

- `frontend/tests/nginx-image.sh` runs in the CI frontend job against the production image.
  It runs twice, once with `ORIGIN_SECRET` unset and once with a fake 48-character value made
  per run (no repository secret). Each time it:
  - runs the image's own entrypoint, then `nginx -t`;
  - checks the expanded configuration (`nginx -T`, never printed): `map_hash_bucket_size` once
    and before the first map, both maps present, every include loaded;
  - starts nginx;
  - makes requests through local stand-ins for the backend and chat: the edge-secret 403s and
    200s, security headers exactly once, and a chat stream that arrives unbuffered.
- The runbook (step 2) runs the same test on the VM before any container is recreated. It also
  runs `nginx -t` with the real environment through `docker compose run --rm --no-deps`.
