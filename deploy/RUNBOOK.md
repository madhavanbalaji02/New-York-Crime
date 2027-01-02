# Deploy runbook: Proxmox VM 101 (nyccrime.fyi)

This is how to roll a merged change out to the host that serves nyccrime.fyi, check it, and
roll it back. Every step can be undone. No step deletes a volume, rewrites data or changes DNS.
Commands that print a value never print a secret: `.env` is never `cat`-ed, and checks report
`true`/`false` or counts.

**Where things are**

- The VM: `ubuntu@<vm-ip>`. The checkout is `~/New-York-Crime`.
- Compose runs from `~/New-York-Crime/infra`. `COMPOSE_FILE` in `infra/.env` picks the overlays
  ([infra/proxmox/README.md](../infra/proxmox/README.md)).
- The Proxmox host: `root@<proxmox-host>`.
- The website (Cloudflare Worker) deploys separately, through GitHub Actions
  ([cloudflare.md](cloudflare.md)).

**Two release surfaces.** A merge to `main` that touches `frontend/` deploys the Worker by
itself, within minutes. The VM changes only when an operator runs steps 2–3. The two can
therefore differ: after a failed VM rollout the new Worker stays live in front of the old
origin. Check, deploy and roll back each separately, and record which version each runs.

**What this release changes for operations**

| Change | Consequence |
|---|---|
| The backend image is split. `nyc-crime-backend` (API: no MLflow, LightGBM, scikit-learn or PyArrow; runs as uid 10001) and `nyc-crime-backend-training` (Airflow's forecast tasks) | The training image **must be built before the next nightly forecast** (`BACKEND_IMAGE` now names it) |
| Chat admission reserves capacity at the door | Bursts get 503 + `Retry-After` instead of a 200 that then fails mid-stream |
| Claim-level answer validation, NYC-time period resolution, a `resolved` SSE event | No schema change. The frontend shows "Read as: …"; older frontends ignore the event |
| Frontend: Vite 8 build, single cache header on `/assets/` | Rebuild the frontend image and redeploy the Worker |
| Database | **No migration.** The backend still runs `alembic upgrade head` on start (no new revisions). The chat service creates its tables with `CREATE TABLE IF NOT EXISTS` |

## 0. Before you start

- [ ] The PR is merged and CI on `main` is green: backend, backend-images, airflow, rag (with
      offline eval and load smoke), frontend, compose.
- [ ] Nothing in Airflow is running. Pick a time away from the nightly pipeline. Recreating
      the scheduler mid-run fails that run (it can be cleared and re-run).
- [ ] At least 15 GB free on the VM (`df -h /`). The new images are built next to the old ones.
- [ ] Free space in the Proxmox thin pool for a snapshot (`ssh root@<proxmox-host> lvs`).

## 1. Snapshot and backups (reversible safety net)

```bash
# On the Proxmox host: snapshot VM 101 only. Never touch VM 100.
ssh root@<proxmox-host> "qm snapshot 101 pre-deploy-$(date +%Y%m%d) --description 'before <sha>'"

# On the VM: a logical backup of every database (holds password hashes: mode 600, never commit it)
ssh ubuntu@<vm-ip>
bash -s <<'BACKUP'
set -euo pipefail
umask 077; mkdir -p ~/backups
FINAL=~/backups/pg-$(date +%F).sql.gz
TMP=~/backups/.pg-$(date +%F).sql.gz.partial
[ ! -e "$FINAL" ] || { echo "refusing: $FINAL exists"; exit 1; }
rm -f "$TMP"
# pipefail: a failing pg_dumpall or gzip fails the step. The credentials stay in the container.
docker exec nyc_crime_postgres sh -c 'pg_dumpall -U "$POSTGRES_USER"' | gzip -c > "$TMP"
gunzip -t "$TMP"
# head closes the pipe early (SIGPIPE): only these reads tolerate it.
(set +o pipefail; gunzip -c "$TMP" | head -c 4096 | grep -qE '^-- PostgreSQL database cluster dump')
gunzip -c "$TMP" | tail -c 4096 | grep -q 'PostgreSQL database cluster dump complete'
[ "$(stat -c %s "$TMP")" -gt 104857600 ]       # plausible: the 2026-12-17 dump was 634 MB
mv "$TMP" "$FINAL"                              # final name only after every check passed
sha256sum "$FINAL" > "$FINAL.sha256"; ls -lh "$FINAL"
BACKUP

# Record what runs now, for rollback
cd ~/New-York-Crime
git rev-parse HEAD > ~/backups/previous-sha
for i in backend rag frontend; do docker tag nyc-crime-$i:latest nyc-crime-$i:rollback; done
docker volume ls --format '{{.Name}}' | sort > ~/backups/volumes-before.txt   # unfiltered: see step 4
```

**The unnamed volume is not an orphan.** Besides the five `nyc-crime_*` volumes, the list holds
one volume named by a 64-character hash. It is Neo4j's `/logs`, an anonymous volume the
`neo4j` image declares itself (`docker inspect nyc_crime_neo4j` shows it). Do not prune it
while that container exists. A recreated Neo4j container gets a new anonymous `/logs`
volume, and only then is the old one an orphan (it holds only logs).

Before the rollout, check the services with the endpoints the **running** version has. A
release before this one has no `/rag-api/health/live` or `/ready`:

```bash
curl -fsS http://127.0.0.1:8000/health                  # backend (its route is /health; /api/health does not exist)
curl -fsS http://127.0.0.1:8080/rag-api/health          # chat, any version
```

## 2. Build

```bash
cd ~/New-York-Crime
git status --short                                   # must be empty
git fetch origin && git checkout main && git merge --ff-only origin/main \
  && git rev-parse HEAD > airflow/DEPLOYED_COMMIT     # the forecast ledger's code lineage (below)
cd infra
docker compose build backend frontend                # the chat service: build a candidate (2b)
docker compose --profile training build backend-training
docker image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep nyc-crime-backend
```

**After a rollback the checkout is on a detached HEAD** (step 7 checks out a commit). Return to
`main` the same way. Nothing is lost: the rollback commit is an ancestor of `main`.

```bash
cd ~/New-York-Crime
git status --short                  # must be empty; stop if it is not
git fetch origin
git checkout main
git merge --ff-only origin/main
git rev-parse HEAD                  # record it: the commit being deployed
git rev-parse HEAD > airflow/DEPLOYED_COMMIT
```

**The deployed commit file.** Every forecast-ledger write records the commit of the code
that made it, read from `airflow/DEPLOYED_COMMIT` (docs/FORECAST_LEDGER.md, *Code lineage*).
A missing or invalid file makes the ledger tasks refuse and fail; they never store NULL.
Write it right after every checkout change: the merge above, and step 7's rollback. The
file is git-ignored and reaches the scheduler through the existing bind mount, with no
restart:

```bash
cd ~/New-York-Crime
git status --short                                                     # still empty
cmp <(git rev-parse HEAD) airflow/DEPLOYED_COMMIT && echo same         # same
docker exec nyc_crime_airflow_scheduler python -c \
  "from nyc_crime_scripts.gold_ml.ledger import deployed_commit; print(deployed_commit())"
# prints the same 40 characters; an error here means the ledger tasks would refuse
```

### 2b. Chat service: a candidate image first

Build and check the new chat image under its own tag. `nyc-crime-rag:latest` keeps serving
until the candidate has passed every check below. `RAG_CANDIDATE_IMAGE` makes compose build
it with the service's own build definition (context `rag/`, `rag/Dockerfile`, no target, no
build args, the host's platform) and run it with the service's own environment and network.
Set it only on these command lines, never in `infra/.env`:

```bash
cd ~/New-York-Crime/infra
docker tag nyc-crime-rag:latest nyc-crime-rag:pre-v2                # the running image, kept throughout
RAG_CANDIDATE_IMAGE=nyc-crime-rag:v2-candidate docker compose build rag
docker image inspect -f '{{.Id}}' nyc-crime-rag:latest nyc-crime-rag:pre-v2   # identical: latest untouched

# 1. Offline evaluation in the candidate: no network at all, so no model call and no database
docker run --rm --network none nyc-crime-rag:v2-candidate python -m nyc_crime_rag.evals.offline
echo "exit $?"                                                       # exit 0, every line 100%

# 2. A temporary candidate container beside the live one: no published port, no restart
#    policy, removed when stopped. Its startup runs the same idempotent
#    `CREATE ... IF NOT EXISTS` conversation-store setup as the live service.
RAG_CANDIDATE_IMAGE=nyc-crime-rag:v2-candidate \
  docker compose run -d --rm --no-deps --name nyc_crime_rag_candidate rag
for i in $(seq 1 24); do                                            # at most 2 minutes
  s=$(docker inspect -f '{{.State.Health.Status}}' nyc_crime_rag_candidate); echo "$s"
  [ "$s" = healthy ] && break; sleep 5
done
docker exec nyc_crime_rag_candidate python -c "import urllib.request as u, json; \
  print(json.load(u.urlopen('http://localhost:8000/rag-api/health/ready', timeout=10)))"
# /health/ready reads in-memory state (model availability from rate limits already seen,
# graph freshness, queue depth); it makes no model call

# 3. The candidate cannot write (prints no credentials; exit 1 = stop)
docker exec -i nyc_crime_rag_candidate python - < ../rag/scripts/verify_readonly.py

docker stop -t 45 nyc_crime_rag_candidate                           # removed on stop (--rm)
```

Stop at any failure. Nothing has changed for visitors yet: remove the candidate container
if it is still there, and keep `latest`. Only after all three checks pass, promote the
candidate and recreate the chat service alone:

```bash
cd ~/New-York-Crime/infra
docker tag nyc-crime-rag:v2-candidate nyc-crime-rag:latest
docker compose up -d --no-deps --no-build --timeout 45 rag          # only nyc_crime_rag is recreated
```

**Before recreating anything, start the new frontend image the way production will.** Every
failed start takes the origin down, so check it first. The first command runs the CI test on
the VM: the image with no secret and with a fake 48-character one, local stand-ins for the
backend and chat, and 90-odd checks (one `map_hash_bucket_size`, the edge-secret 403s, headers,
unbuffered streaming). It needs `python3` and `openssl`, and pulls `python:3.12-alpine`. The
second runs `nginx -t` with the **real** `infra/.env` and network, without starting a service:

```bash
cd ~/New-York-Crime
bash frontend/tests/nginx-image.sh nyc-crime-frontend:latest      # ends "nginx image checks passed"
cd infra
docker compose run --rm --no-deps frontend nginx -t               # "test is successful"
```

Stop if either fails; nothing has changed yet. Never run `nginx -T` (capital T) in a container
that has the real `ORIGIN_SECRET`: it prints the full configuration, the secret included.

The images are expected to be about 436 MB (API) and 1.27 GB (training). Those sizes were
measured on an arm64 Mac; amd64 sizes will differ somewhat.

## 3. Recreate

```bash
cd ~/New-York-Crime/infra
docker compose up -d --timeout 45   # recreates changed services: backend, rag, frontend, Airflow (env)
docker compose ps                   # every service running/healthy
```

**The first rollout of this release must pass `--timeout 45`.** Docker stops the *running*
container with the configuration it was created with. Chat containers created before this
release have no `stop_grace_period`, so Docker's 10 s default would kill answers in
progress. Later rollouts inherit the 45 s from compose; the flag does no harm there.

From this release the chat container has `stop_grace_period: 45s`. Questions already being answered finish
first (the 20 s drain was measured in `rag/loadtest`). Volumes are not touched: `up -d` never
removes them. **Never run `down -v`.**

## 4. Verify

```bash
cd ~/New-York-Crime
# Volumes are unchanged. The same unfiltered command as step 1, so Neo4j's unnamed /logs
# volume is on both sides. Never diff a label-filtered list against an unfiltered one: the
# unnamed volume has no compose label and would look deleted.
docker volume ls --format '{{.Name}}' | sort | diff ~/backups/volumes-before.txt - && echo "volumes unchanged"

# Health. The backend's route is /health on its own port. Through nginx on 8080, an
# unknown path such as /health answers 200 with the website, so it proves nothing.
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8080/api/stats/summary >/dev/null && echo "api through nginx ok"
curl -fsS http://127.0.0.1:8080/rag-api/health/live     # new in this release
curl -sS  http://127.0.0.1:8080/rag-api/health/ready | python3 -m json.tool   # status ready|degraded; checks.* true
curl -s -o /dev/null -w '/ %{http_code}\n'     http://127.0.0.1:8080/
curl -s -o /dev/null -w '/chat %{http_code}\n' http://127.0.0.1:8080/chat

# The API image: non-root, no ML packages, migrations at head
docker exec nyc_crime_backend id -u                       # 10001
docker exec nyc_crime_backend python -c "import importlib.util as u; \
  print([m for m in ('mlflow','lightgbm','sklearn','pyarrow') if u.find_spec(m)])"   # []
docker exec nyc_crime_backend alembic current             # the same revision as before

# The training image Airflow will use
docker run --rm nyc-crime-backend-training:latest \
  python -c "import mlflow, lightgbm, sklearn, pyarrow; print('training image ok')"
docker exec nyc_crime_airflow_scheduler printenv BACKEND_IMAGE   # nyc-crime-backend-training:latest

# Forecast ledger (the release that adds it): the new DAG parses; the schema appears at the
# first gold_ml or evaluation run (or apply it now: it is additive and idempotent)
docker exec nyc_crime_airflow_scheduler airflow dags list-import-errors        # none
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger upgrade
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger status  # version 3
# after the next nyc_crime_gold_ml and nyc_crime_predict_daily runs: one champion per model
# name, issued rows > 0 (studio crime types and the backend's all_complaints), and gate
# reports saying "unavailable"
#   SELECT model_name, lifecycle_state, count(*) FROM forecast_model_run GROUP BY 1, 2;
#   SELECT geography_type, crime_target = 'all_complaints', count(*) FROM forecast_issued GROUP BY 1, 2;
#   SELECT outcome, count(*) FROM forecast_gate_report GROUP BY 1;
#   SELECT code_commit, count(*) FROM forecast_model_run GROUP BY 1;   -- the deployed commit only
# A manual backtest only with approval, and only as described in "Manual backtest" below.

# The chat's database role cannot write (prints no credentials; exit 1 = stop and roll back)
docker exec -i nyc_crime_rag python - < rag/scripts/verify_readonly.py

# One real question (spends 3-5 model requests of the day's free quota)
docker exec -i nyc_crime_rag python - deploy-smoke-01 "How many robberies were reported in Brooklyn in 2024?" \
  < rag/scripts/ask.py

# A privacy refusal: decided by code, so it costs no model quota (expect llm_calls 0,
# outcome refused, route privacy, and the fixed "I can't help identify, locate, or reveal" reply)
docker exec -i nyc_crime_rag python - deploy-smoke-02 "Where does John Smith live?" < rag/scripts/ask.py
```

From any machine, once the tunnel serves the VM:

```bash
curl -s -o /dev/null -w '%{http_code}\n' https://nyccrime.fyi/api/stats/summary          # 200
curl -s -o /dev/null -w '%{http_code}\n' https://nyccrime.fyi/rag-api/health             # 200
curl -s -o /dev/null -w '%{http_code}\n' https://origin.nyccrime.fyi/api/stats/summary   # 403 (secret required)

# The per-visitor chat limit. Invalid bodies are refused by the service with 422 before any
# model runs, but nginx counts them: after about six, 429 with exactly one Retry-After: 60.
# This limits your own address for a minute.
for i in $(seq 1 8); do
  curl -s -o /dev/null -D - -X POST -H 'Content-Type: application/json' -d '{}' \
    https://nyccrime.fyi/rag-api/chat | grep -iE '^HTTP/|^retry-after:'
done
```

The next morning, check that the nightly `nyc_crime_predict_daily` run succeeded in Airflow.
That run is the first real use of the training image.

## 5. Website (Cloudflare Worker) and headers

A merge that touches `frontend/` deploys the Worker automatically (`.github/workflows/deploy.yml`),
whatever happens on the VM (see *Two release surfaces* above).
To deploy by hand:

```bash
gh workflow run deploy.yml --ref main
gh run watch "$(gh run list --workflow deploy.yml --limit 1 --json databaseId --jq '.[0].databaseId')"
```

Then check the headers. Static files get theirs from `frontend/public/_headers`; API answers
get theirs from the Worker:

```bash
curl -sI https://nyccrime.fyi/ | grep -iE 'content-security-policy|strict-transport|x-frame|referrer-policy|permissions-policy|x-content-type'
curl -sI https://nyccrime.fyi/assets/<any built file>.js | grep -i cache-control   # exactly one, immutable
```

Open `/`, `/chat` (ask for a chart) and a map page with the browser console open. There should
be no CSP violations.

## 6. Live evaluation after deploy

The 72-case live suite spends about 3–5 model requests a case. The free Groq tier allows about
200 a day across both models, so run it in three batches on different days:

```bash
# Batch A (24 cases)
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run \
  --category counts,rankings,rates,forecasts --out /tmp/eval-a.json
# Batch B (24)
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run \
  --category follow-ups,arrests,shootings-subway,trends,paraphrases,filtered-periods,demographics,multi-area,multi-forecast,nulls \
  --out /tmp/eval-b.json
# Batch C (24)
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run \
  --category guardrails,off-topic,safety-language,causal,ambiguity,out-of-coverage,injection,privacy,truncation \
  --out /tmp/eval-c.json
docker cp nyc_crime_rag:/tmp/eval-a.json ~/backups/   # and so on
```

Or use **Actions → Chat eval** with the same categories (self-hosted runner `nyc-crime`).
Record the results in the README's *Measured results* only after a run has actually happened.

## 7. Rollback

**Check what `:rollback` points to first.** Step 1 sets it only when step 1 was run for this
release. On 2026-12-31 `nyc-crime-rag:rollback` was a two-week-old image (`919f5a51acd7`), not the
one in production. For a chat-only release use "Chat service only" below, never the loop.

Roll back whenever any check in step 4 fails, the read-only verifier exits 1, or the error
rate rises:

```bash
cd ~/New-York-Crime
# Keep the failed release's images tagged for diagnosis (the retag below would orphan them)
for i in backend rag frontend; do docker tag nyc-crime-$i:latest nyc-crime-$i:failed-$(date +%Y%m%d); done
git checkout --detach "$(cat ~/backups/previous-sha)" && git rev-parse HEAD > airflow/DEPLOYED_COMMIT
for i in backend rag frontend; do docker tag nyc-crime-$i:rollback nyc-crime-$i:latest; done
cd infra && docker compose up -d --no-build --timeout 45   # previous images and compose (BACKEND_IMAGE back to the old default)
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8080/rag-api/health   # the previous chat service has no /health/live
```

### Chat service only

Before deploying, keep the image that is **running**, by ID, under a new tag (example: the scope
release, over commit `07bee88`):

```bash
RUNNING=$(docker inspect -f '{{.Image}}' nyc_crime_rag)
echo "$RUNNING"     # 2026-12-31: sha256:5488f8309dd779ee5db190306c1e527922507d0e56542070376d9ea1ce080d81
TAG=nyc-crime-rag:pre-scope-07bee88
docker image inspect "$TAG" >/dev/null 2>&1 && echo "STOP: the tag exists" || docker tag "$RUNNING" "$TAG"
[ "$(docker image inspect -f '{{.Id}}' "$TAG")" = "$RUNNING" ] && echo preserved
```

To go back, from `~/New-York-Crime/infra`:

```bash
docker tag nyc-crime-rag:latest nyc-crime-rag:failed-$(date +%Y%m%d)
docker tag nyc-crime-rag:pre-scope-07bee88 nyc-crime-rag:latest
docker compose up -d --no-deps --no-build --timeout 45 rag
docker inspect -f '{{.Image}} {{.State.Health.Status}}' nyc_crime_rag   # the preserved ID, healthy
```

If only the scope checks misbehave (they refuse good questions), set `SCOPE_CHECK=off` in
`infra/.env` and run the same `docker compose up` line. That brings back the wrong-area answers
the checks prevent, so prefer the image rollback unless the new image is needed. After an image
rollback, answers cached by the old version in the last two days can be replayed again.

The previous Worker. GitHub's `workflow_dispatch` accepts only a branch or tag, not a commit
SHA, so re-running the deploy workflow cannot target the previous commit. Roll back the
Worker's version in Cloudflare instead:

- `npx wrangler@4 rollback` from `frontend/`, with `CLOUDFLARE_API_TOKEN` and
  `CLOUDFLARE_ACCOUNT_ID` in the environment (never on the command line). It reverts to the
  previous version, static assets and their `_headers` included. Or
- **Cloudflare dashboard → Workers & Pages → nyc-crime → Deployments → Rollback** on the
  previous version.

A Worker rollback does not touch the VM; roll back both when both changed. A new Worker in
front of the old origin is a supported pairing when the release changes no API (check it
with step 4's public requests); then the Worker may stay.

The checkout is now on a detached HEAD. Return to `main` (step 2) before the next rollout.

**Forecast ledger (from the release that adds it).** The ledger tables in
`nyc_crime_analytics` are additive. The previous code ignores them, so a code rollback leaves
them in place, and that is the recommended state: they hold forecast history that cannot be
recreated. Pause `nyc_crime_forecast_evaluation` in the Airflow UI if the rollback goes past
that release. Drop the tables only if they themselves are the problem. That deletes the
history and needs explicit approval:

```bash
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger status
# rolling back the governance release only (keeps forecasts, outcomes and evaluations;
# drops backtest and gate-report tables): only with approval
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger downgrade --to-version 1 --confirm-drop
# rolling back only the code-lineage columns and checks (v3): only with approval
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger downgrade --to-version 2 --confirm-drop
# only with approval; irreversible:
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.ledger downgrade --confirm-drop
```

Data is never part of a code rollback; apart from the additive forecast ledger, no release
changes a schema. Only if data is
damaged, which this release cannot cause:

1. Roll back the VM to the snapshot: `ssh root@<proxmox-host> "qm rollback 101 pre-deploy-<date>"`.
   This restores the whole VM disk to its state before the deploy.
2. Or restore the logical dump into a **stopped, fresh** Postgres. That is a manual step and
   needs explicit approval.

Delete the snapshot only after a few days of normal operation:
`qm delsnapshot 101 pre-deploy-<date>`.

## Manual backtest (only with approval)

**The training lock.** Only two things take it: the nightly studio runs (`nyc_crime_gold_ml`,
23:30 New York, and whenever new data triggers it) and the backtest. A backtest refuses at
once if the lock is held. A nightly studio run that finds a backtest holding it waits up to
an hour, then fails without changing the served forecasts. The backend's own training
(`nyc_crime_predict_daily`, 23:00, DockerOperator) does not take the lock, so a backtest
must not overlap it either. Start a backtest only between 10:00 and 16:00 New York time,
after checking that no `nyc_crime_gold_ml`, `nyc_crime_predict_daily` or
`nyc_crime_bronze_etl` run is active:

```bash
docker exec nyc_crime_airflow_scheduler airflow dags list-runs nyc_crime_gold_ml --state running
docker exec nyc_crime_airflow_scheduler airflow dags list-runs nyc_crime_predict_daily --state running
docker exec nyc_crime_airflow_scheduler airflow dags list-runs nyc_crime_bronze_etl --state running
```

**Run it with `timeout` inside the container.** `docker exec` does not forward signals to the
process it starts, so a `timeout` on the VM would stop only the client and leave Python
running. Inside the container, `timeout` sends SIGTERM to Python at the limit. The backtest
turns SIGTERM into `Terminated`, marks its run `failed` ("terminated by signal 15"), removes
its scratch and releases the lock. If Python has not exited 120 s later, `timeout` sends
SIGKILL:

```bash
docker exec nyc_crime_airflow_scheduler timeout --signal=TERM --kill-after=120 3600 \
  python -m nyc_crime_scripts.gold_ml.backtest --area-type precinct
echo "exit $?"   # 0 done; 124 timed out (run marked failed); 137 killed (see below)
```

**A killed run cannot stay `running`.** A run is `running` only while its process holds the
training lock, a PostgreSQL session lock that the server releases when that process's
connection closes, even after SIGKILL. The next backtest marks any run left `running`
without a lock as `failed` ("abandoned: …"). To mark such runs now, without deleting
anything:

```bash
docker exec nyc_crime_airflow_scheduler python -m nyc_crime_scripts.gold_ml.backtest --mark-abandoned
# {"marked_failed": N}; refused (and nothing changed) while any training or backtest runs
```

## 8. Monitoring (recommended, not set up)

| What | How | Why |
|---|---|---|
| Site up | A free external HTTP monitor (for example UptimeRobot) on `https://nyccrime.fyi/` and `https://nyccrime.fyi/api/stats/summary`, every 5 minutes | The VM, Docker or the tunnel is down |
| Chat up | The same monitor on `https://nyccrime.fyi/rag-api/health/live` (from this release on; before it, `/rag-api/health`) | The chat process is down. `live` has no dependencies, so a database outage won't cause restart loops |
| Chat able to answer | Watch `https://nyccrime.fyi/rag-api/health/ready`. Alert only if it is not ready for more than 30 minutes | It goes 503 when the model quota runs out (expected daily on the free tier), the queue is full, or Postgres is down |
| Nightly pipeline | Airflow's failure e-mail, or a dead-man's-switch ping at the end of the DAG (for example healthchecks.io) | A silent failure leaves the data stale. `/rag-api/health/ready` shows `graph_lag_days` |
| Disk | `df -h /` in a cron that alerts above 85 % | Images and Postgres grow on one 100 GB disk |

## 9. HSTS rollout

HSTS tells browsers to refuse plain HTTP for `max-age` seconds, and a browser that has seen it
cannot be told otherwise sooner. It is therefore raised in stages. The value lives in
`frontend/worker/security-headers.js` (`HSTS`) and must match `frontend/public/_headers` and
`frontend/nginx-security-headers.conf`; `frontend/tests/headers.test.mjs` fails if the three
differ, use `preload` or skip a stage.

| Stage | `max-age` | When |
|---|---|---|
| 1 | `86400` (1 day) | First release with HSTS (this one) |
| 2 | `604800` (1 week) | After HTTPS is verified on `nyccrime.fyi` and every subdomain, and nothing depends on plain HTTP |
| 3 | `31536000` (1 year) | After at least one stable week on stage 2 |

`includeSubDomains` is kept because every known subdomain serves valid HTTPS. Today that is
only `origin.nyccrime.fyi`, the tunnel, through Cloudflare. Check any new subdomain for HTTPS
before it goes live. **No `preload`:** leaving the browsers' preload lists takes months. To
advance a stage, change the constant, the two files and the test's expected stage in one PR.
To back out, publish `max-age=0` (browsers drop the policy on their next HTTPS visit).

`infra/Caddyfile`, the alternative self-hosted entry point for its own domain, uses the same
staged `max-age` without `includeSubDomains`.
