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
umask 077; mkdir -p ~/backups
docker exec nyc_crime_postgres sh -c 'pg_dumpall -U "$POSTGRES_USER"' \
  | gzip > ~/backups/pg-$(date +%F).sql.gz
gunzip -t ~/backups/pg-$(date +%F).sql.gz && ls -lh ~/backups/pg-$(date +%F).sql.gz

# Record what runs now, for rollback
cd ~/New-York-Crime
git rev-parse HEAD > ~/backups/previous-sha
for i in backend rag frontend; do docker tag nyc-crime-$i:latest nyc-crime-$i:rollback; done
docker volume ls --filter label=com.docker.compose.project=nyc-crime --format '{{.Name}}' \
  | sort > ~/backups/volumes-before.txt
```

## 2. Build

```bash
cd ~/New-York-Crime
git fetch origin && git checkout main && git pull --ff-only
cd infra
docker compose build backend rag frontend
docker compose --profile training build backend-training
docker image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep nyc-crime-backend
```

The images are expected to be about 436 MB (API) and 1.27 GB (training). Those sizes were
measured on an arm64 Mac; amd64 sizes will differ somewhat.

## 3. Recreate

```bash
cd ~/New-York-Crime/infra
docker compose up -d          # recreates only changed services: backend, rag, frontend, Airflow (env)
docker compose ps             # every service running/healthy
```

The chat container has `stop_grace_period: 45s`. Questions already being answered finish
first (the 20 s drain was measured in `rag/loadtest`). Volumes are not touched: `up -d` never
removes them. **Never run `down -v`.**

## 4. Verify

```bash
cd ~/New-York-Crime
# Volumes are unchanged
docker volume ls --filter label=com.docker.compose.project=nyc-crime --format '{{.Name}}' \
  | sort | diff ~/backups/volumes-before.txt - && echo "volumes unchanged"

# Health, through nginx as the Worker reaches it
curl -fsS http://127.0.0.1:8080/api/health
curl -fsS http://127.0.0.1:8080/rag-api/health/live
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

# The chat's database role cannot write (prints no credentials; exit 1 = stop and roll back)
docker exec -i nyc_crime_rag python - < rag/scripts/verify_readonly.py

# One real question (spends 3-5 model requests of the day's free quota)
docker exec -i nyc_crime_rag python - deploy-smoke-01 "How many robberies were reported in Brooklyn in 2024?" \
  < rag/scripts/ask.py
```

From any machine, once the tunnel serves the VM:

```bash
curl -s -o /dev/null -w '%{http_code}\n' https://nyccrime.fyi/api/health          # 200
curl -s -o /dev/null -w '%{http_code}\n' https://nyccrime.fyi/rag-api/health      # 200
curl -s -o /dev/null -w '%{http_code}\n' https://origin.nyccrime.fyi/api/health   # 403 (secret required)
```

The next morning, check that the nightly `nyc_crime_predict_daily` run succeeded in Airflow.
That run is the first real use of the training image.

## 5. Website (Cloudflare Worker) and headers

A merge that touches `frontend/` deploys the Worker automatically (`.github/workflows/deploy.yml`).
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

Roll back whenever any check in step 4 fails, the read-only verifier exits 1, or the error
rate rises:

```bash
cd ~/New-York-Crime
git checkout "$(cat ~/backups/previous-sha)"
for i in backend rag frontend; do docker tag nyc-crime-$i:rollback nyc-crime-$i:latest; done
cd infra && docker compose up -d --no-build   # previous images and compose (BACKEND_IMAGE back to the old default)
docker compose ps && curl -fsS http://127.0.0.1:8080/rag-api/health
```

The previous Worker: **Actions → Deploy → Run workflow** on the previous commit
(`gh workflow run deploy.yml --ref <previous-sha>`).

Data is never part of a code rollback; this release changes no schema. Only if data is
damaged, which this release cannot cause:

1. Roll back the VM to the snapshot: `ssh root@<proxmox-host> "qm rollback 101 pre-deploy-<date>"`.
   This restores the whole VM disk to its state before the deploy.
2. Or restore the logical dump into a **stopped, fresh** Postgres. That is a manual step and
   needs explicit approval.

Delete the snapshot only after a few days of normal operation:
`qm delsnapshot 101 pre-deploy-<date>`.

## 8. Monitoring (recommended, not set up)

| What | How | Why |
|---|---|---|
| Site up | A free external HTTP monitor (for example UptimeRobot) on `https://nyccrime.fyi/` and `https://nyccrime.fyi/api/health`, every 5 minutes | The VM, Docker or the tunnel is down |
| Chat up | The same monitor on `https://nyccrime.fyi/rag-api/health/live` | The chat process is down. `live` has no dependencies, so a database outage won't cause restart loops |
| Chat able to answer | Watch `https://nyccrime.fyi/rag-api/health/ready`. Alert only if it is not ready for more than 30 minutes | It goes 503 when the model quota runs out (expected daily on the free tier), the queue is full, or Postgres is down |
| Nightly pipeline | Airflow's failure e-mail, or a dead-man's-switch ping at the end of the DAG (for example healthchecks.io) | A silent failure leaves the data stale. `/rag-api/health/ready` shows `graph_lag_days` |
| Disk | `df -h /` in a cron that alerts above 85 % | Images and Postgres grow on one 100 GB disk |
