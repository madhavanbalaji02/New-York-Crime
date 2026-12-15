# The public site: Cloudflare and GitHub Actions

**Live at https://nyccrime.fyi** (also https://nyc-crime.madhavanbalaji02.workers.dev).

The website runs on Cloudflare Workers, and GitHub Actions redeploys it on every merge to
`main` that touches `frontend/`. The data, API and chat keep running in Docker on the host
computer; a Cloudflare Tunnel connects them to the website without opening any ports.

```
visitor ──▶ nyccrime.fyi (Cloudflare Worker) ── the React site, static files
               │ /api, /rag-api  + X-Origin-Secret, X-Visitor-IP
               ▼
        origin.nyccrime.fyi (Cloudflare Tunnel)
               ▼
        cloudflared container ──▶ nginx :8081 ──▶ backend, chat      (host computer, Docker)
```

| Piece | Where | Cost |
|---|---|---|
| Website | Worker `nyc-crime`, static assets (`frontend/wrangler.jsonc`, `frontend/worker/`) | Free: 100,000 requests a day |
| Deploys | `.github/workflows/deploy.yml` | Free for a public repository |
| API, data, chat | Docker on the host computer | Free |
| Tunnel | Tunnel `nyc-crime`, container `nyc_crime_cloudflared` (`infra/docker-compose.cloudflare.yml`) | Free |
| Domain | `nyccrime.fyi`, Cloudflare Registrar | About $10 a year |

**What to expect:** the website itself is always up. Charts, maps and the chat need the host
computer to be on, awake and running Docker; while it isn't, they say *"The data server is
offline right now"*. For a site that is always fully up, run the stack on a server
([README.md](README.md)); the tunnel works the same there.

## How the pieces fit

- **Worker** (`frontend/worker/index.js`). Static files are served directly; only `/api/*`
  and `/rag-api/*` run the Worker, which forwards them to `ORIGIN_URL`. It adds the shared
  secret and the visitor's address. When the tunnel is down it answers with a JSON 503
  instead of Cloudflare's error page.
- **nginx** (`frontend/nginx.conf`, `frontend/nginx-site.conf`). Port 80 serves
  `localhost:8080` and the Caddy setup, unchanged. Port 8081, reached only through the tunnel,
  answers 403 unless `X-Origin-Secret` matches `ORIGIN_SECRET`, and then takes the client
  address from `X-Visitor-IP`, so the chat limit applies to each visitor rather than to
  Cloudflare as a whole.
- **Tunnel.** Configured in Cloudflare (*remotely managed*): its one route sends
  `origin.nyccrime.fyi` to `http://nyc_crime_frontend:8081`. A request there without the
  secret gets 403.

## Where the keys live

| Key | Where | Used by |
|---|---|---|
| Cloudflare API token | GitHub secret `CLOUDFLARE_API_TOKEN`; also `CLOUDFLARE_API_TOKEN` in `infra/.env` for the API calls below | Deploy workflow |
| Cloudflare account ID | GitHub secret `CLOUDFLARE_ACCOUNT_ID` | Deploy workflow |
| Shared secret | GitHub secret `ORIGIN_SECRET` and `ORIGIN_SECRET` in `infra/.env`, same value | Worker and nginx |
| Tunnel address | GitHub variable `ORIGIN_URL` = `https://origin.nyccrime.fyi` | Worker |
| Tunnel token (`eyJ…`) | `CLOUDFLARE_TUNNEL_TOKEN` in `infra/.env` | `cloudflared` |

`infra/.env` is git-ignored. It also sets
`COMPOSE_FILE=docker-compose.yml:docker-compose.cloudflare.yml`, so a plain
`docker compose up -d` always includes the tunnel. Without it, a restart would bring the
website container back without the secret and the public site would lose its data.

**Two different tokens.** The *API token* starts with `cfut_` and lets GitHub and scripts
manage Cloudflare. The *tunnel token* starts with `eyJ` and only lets `cloudflared` connect.
Don't swap them.

## Setting it up again from scratch

### 1. Domain

Cloudflare dashboard → **Domain Registration → Register Domains**. A domain bought there is
added to the account with Cloudflare's nameservers, ready to use.

### 2. API token

**My Profile → API Tokens → Create Token → Edit Cloudflare Workers** template, then add two
permissions before creating it:

| Section | Permission | Level |
|---|---|---|
| Account | Workers Scripts (from the template) | Edit |
| Account | **Cloudflare Tunnel** (some screens: *Cloudflare One Connector: cloudflared*) | **Edit** |
| Zone, your domain | Workers Routes (from the template) | Edit |
| Zone, your domain | **DNS** | **Edit** |

Tunnel *Read* is not enough: listing tunnels works but creating one fails with
"Authentication error". Editing a token's permissions later keeps its value.

Put it in `infra/.env` as `CLOUDFLARE_API_TOKEN=`. The **account ID** is in the dashboard's
address bar and on the Workers & Pages overview.

### 3. Shared secret

```sh
echo "ORIGIN_SECRET=$(openssl rand -hex 32)" >> infra/.env
```

### 4. GitHub secrets and variable

Copied from `infra/.env` without showing the values (`gh` must be logged in):

```sh
cd infra
grep '^CLOUDFLARE_API_TOKEN=' .env | cut -d= -f2- | tr -d '\n' | gh secret set CLOUDFLARE_API_TOKEN
grep '^ORIGIN_SECRET=' .env | cut -d= -f2- | tr -d '\n' | gh secret set ORIGIN_SECRET
gh secret set CLOUDFLARE_ACCOUNT_ID --body "<account id>"
gh variable set ORIGIN_URL --body "https://origin.<your domain>"
```

Set `ORIGIN_URL` **before the first deploy**: the workflow fails if it is missing. It can
point at the tunnel before the tunnel exists; the site then says its data server is offline.

### 5. Tunnel, route and DNS record

With the API token from step 2 and `jq` (this is what created the current tunnel):

```sh
cd infra
CF=$(grep '^CLOUDFLARE_API_TOKEN=' .env | cut -d= -f2-)
A=<account id>
Z=$(curl -s -H "Authorization: Bearer $CF" \
  "https://api.cloudflare.com/client/v4/zones?name=<your domain>" | jq -r '.result[0].id')
API=https://api.cloudflare.com/client/v4

# Create the tunnel, managed from Cloudflare.
T=$(curl -s -X POST -H "Authorization: Bearer $CF" -H "Content-Type: application/json" \
  "$API/accounts/$A/cfd_tunnel" \
  -d "{\"name\":\"nyc-crime\",\"config_src\":\"cloudflare\",\"tunnel_secret\":\"$(openssl rand -base64 32)\"}" \
  | jq -r .result.id)

# Its one route: origin.<domain> → nginx's Cloudflare port. Anything else gets 404.
curl -s -X PUT -H "Authorization: Bearer $CF" -H "Content-Type: application/json" \
  "$API/accounts/$A/cfd_tunnel/$T/configurations" \
  -d '{"config":{"ingress":[{"hostname":"origin.<your domain>","service":"http://nyc_crime_frontend:8081"},{"service":"http_status:404"}]}}'

# DNS: origin.<domain> → the tunnel.
curl -s -X POST -H "Authorization: Bearer $CF" -H "Content-Type: application/json" \
  "$API/zones/$Z/dns_records" \
  -d "{\"type\":\"CNAME\",\"name\":\"origin\",\"content\":\"$T.cfargotunnel.com\",\"proxied\":true}"

# The tunnel token, into .env without printing it.
echo "CLOUDFLARE_TUNNEL_TOKEN=$(curl -s -H "Authorization: Bearer $CF" \
  "$API/accounts/$A/cfd_tunnel/$T/token" | jq -r .result)" >> .env
```

Or in the dashboard: **Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared**,
pick **Docker**, copy the `eyJ…` token from the command shown into `.env` as
`CLOUDFLARE_TUNNEL_TOKEN=`, then add a public hostname: subdomain `origin`, your domain,
type `HTTP`, URL `nyc_crime_frontend:8081`.

### 6. Start the tunnel

```sh
cd infra
echo "COMPOSE_FILE=docker-compose.yml:docker-compose.cloudflare.yml" >> .env
docker compose up -d
docker logs nyc_crime_cloudflared 2>&1 | grep "Registered tunnel connection"
```

Four registered connections mean the tunnel is up; it shows **Healthy** in the dashboard.

### 7. Deploy

`frontend/wrangler.jsonc` already names the domain (`routes`, `custom_domain: true`); for
another domain, change it there. Then **Actions → Deploy → Run workflow**, or
`gh workflow run deploy.yml`. The first deploy attaches the domain and creates its DNS
record and certificate; the site answers within a minute.

### 8. Check

```sh
curl -s -o /dev/null -w '%{http_code}\n' https://origin.<your domain>/api/analytics   # 403
curl -s -o /dev/null -w '%{http_code}\n' https://<your domain>/api/analytics          # 200
docker logs nyc_crime_frontend 2>&1 | grep '/api/' | tail -1   # first field: a visitor's address
```

## Day to day

- **Website changes** go live when a pull request touching `frontend/` is merged; watch
  **Actions → Deploy**. The log ends with both addresses.
- **API, chat and pipeline changes** run on the host computer: `docker compose up -d --build`
  in `infra/`.
- **Keep the computer awake** while the site should have data: System Settings → Battery (or
  Energy) → *Prevent automatic sleeping when the display is off*, and start Docker Desktop at
  login. `cloudflared` restarts with Docker.
- **Admin pages** (Airflow, MinIO, Neo4j, MLflow) are not routed through the tunnel and stay
  on `localhost`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Deploy fails: *Value for var ORIGIN_URL not found* | GitHub variable missing | Step 4 |
| Site loads, data says *offline* | Host asleep, Docker stopped, or tunnel down | Wake it; `docker compose up -d`; check `docker logs nyc_crime_cloudflared` |
| `/api` returns 403 on the site | Website container started without `ORIGIN_SECRET`, or the secret differs from GitHub's | Check `COMPOSE_FILE` in `.env`, `docker compose up -d`; re-copy the secret (step 4) and redeploy |
| `cloudflared` exits | `CLOUDFLARE_TUNNEL_TOKEN` holds the API token (`cfut_…`) instead of the tunnel token (`eyJ…`) | Step 5's last command |
| API call answers *Authentication error* | Token lacks that permission, or has Read instead of Edit | Step 2 |
| Domain doesn't resolve right after the first deploy | Browser or resolver cached the earlier "no such name" | Wait a few minutes or use a private window |

## Limits to know

The chat's daily Groq quota and per-visitor limit are the same as on a server
([README.md](README.md#limits-to-know)). The Workers free plan allows 100,000 requests a day;
each page view is a handful.
