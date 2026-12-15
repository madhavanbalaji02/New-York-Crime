# Putting the site online with Cloudflare and GitHub Actions

The website runs on Cloudflare Workers, served from Cloudflare's network, and GitHub Actions
redeploys it on every merge to `main`. The data, API and chat keep running in Docker on your
own computer; a Cloudflare Tunnel connects them to the website without opening any ports.

```
visitor ──▶ Cloudflare Worker ──(the React site, static files)
               │ /api, /rag-api
               ▼
        Cloudflare Tunnel ──▶ cloudflared container ──▶ nginx :8081 ──▶ backend, chat
                                 (your computer, docker compose)
```

| Piece | Where | Cost |
|---|---|---|
| Website | Cloudflare Workers static assets (`frontend/wrangler.jsonc`, `frontend/worker/`) | Free: 100,000 requests a day |
| Deploys | GitHub Actions (`.github/workflows/deploy.yml`) | Free for a public repository |
| API, data, chat | Docker on your computer | Free |
| Tunnel | `cloudflared` (`infra/docker-compose.cloudflare.yml`) | Free |
| Domain | Cloudflare Registrar | About $10 a year for a `.com` |

**What to expect:** the website itself is always up. Charts, maps and the chat need the
computer running Docker to be on, awake and online; while it isn't, they say *"The data
server is offline right now"*. For a site that is always fully up, run the stack on a server
instead ([README.md](README.md)); the tunnel works the same there.

## 1. Buy a domain

Cloudflare dashboard → **Domain Registration → Register Domains**. Search for a name, buy
it. Cloudflare sells at cost and adds the domain to your account straight away. The tunnel
needs a domain in your Cloudflare account; the website works before you have one, at a free
`workers.dev` address.

## 2. Make the shared secret

The Worker proves its requests are genuine with a secret that only it and your computer
know. On your Mac:

```sh
openssl rand -hex 32
```

Add it to `infra/.env` as `ORIGIN_SECRET=<the value>`. You also give it to GitHub in step 4.

## 3. Create a Cloudflare API token for GitHub

Cloudflare dashboard → your profile icon → **My Profile → API Tokens → Create Token** → use
the **Edit Cloudflare Workers** template. Under *Account Resources* pick your account; under
*Zone Resources* pick *All zones from an account* and your account (needed to put the site on
your domain). **Continue to summary → Create Token**, and copy it: it is shown once.

Your **account ID** is on the **Workers & Pages** overview page (right-hand side), and is the
long hex string in the dashboard's address bar.

## 4. Give GitHub the keys

GitHub repository → **Settings → Secrets and variables → Actions → New repository secret**,
three times:

| Name | Value |
|---|---|
| `CLOUDFLARE_API_TOKEN` | the token from step 3 |
| `CLOUDFLARE_ACCOUNT_ID` | your account ID |
| `ORIGIN_SECRET` | the secret from step 2 |

Or from a terminal: `gh secret set CLOUDFLARE_API_TOKEN` (it prompts for the value), and the
same for the other two.

## 5. First deploy

GitHub repository → **Actions → Deploy → Run workflow**. When it finishes (about a minute),
the log ends with the site's address, `https://nyc-crime.<your-subdomain>.workers.dev`. If
Cloudflare asks you to pick a `workers.dev` subdomain first, do so on the **Workers & Pages**
page and run the workflow again.

The site loads now; its data appears after the tunnel in steps 6–8.

## 6. Create the tunnel

Cloudflare dashboard → **Zero Trust → Networks → Tunnels → Create a tunnel** →
**Cloudflared** → name it `nyc-crime` → **Save tunnel**.

On *Install and run a connector*, choose **Docker**. The command shown ends in
`--token eyJ...`: copy that long token and add it to `infra/.env` as
`CLOUDFLARE_TUNNEL_TOKEN=<the token>`. Ignore the rest of the command. Click **Next**.

On *Route traffic*, add a **public hostname**:

| Field | Value |
|---|---|
| Subdomain | `origin` |
| Domain | your domain |
| Service type | `HTTP` |
| URL | `nyc_crime_frontend:8081` |

**Save tunnel.**

## 7. Start the tunnel

```sh
cd infra
docker compose -f docker-compose.yml -f docker-compose.cloudflare.yml up -d
```

This adds the `cloudflared` container and restarts the website container with the secret.
In a minute the tunnel shows **Healthy** in the dashboard. Use the same command whenever you
start the stack from now on.

Check it from outside: `https://origin.<your domain>/api/analytics` must answer **403**.
Only the Worker, which knows the secret, gets data.

## 8. Connect the website to the tunnel

GitHub → **Settings → Secrets and variables → Actions → Variables → New repository
variable**: `ORIGIN_URL` = `https://origin.<your domain>`. Then **Actions → Deploy → Run
workflow**. The `workers.dev` site now shows data.

## 9. Put the site on your domain

Add to `frontend/wrangler.jsonc`, with your domain:

```jsonc
"routes": [{ "pattern": "<your domain>", "custom_domain": true }]
```

Merge it to `main`; the deploy creates the DNS record and HTTPS certificate. The site is at
`https://<your domain>`.

## Day to day

- **Website changes** go live by themselves when a pull request touching `frontend/` is
  merged. **Actions → Deploy** shows each run.
- **API, chat and pipeline changes** run on your computer: rebuild them with the command in
  step 7 plus `--build`.
- **Keep the computer awake** while the site should have data: System Settings → Battery (or
  Energy) → *Prevent automatic sleeping when the display is off*, and have Docker Desktop
  start at login.
- **Admin pages** (Airflow, MinIO, Neo4j, MLflow) are not routed through the tunnel and stay
  on `localhost`.

## Limits to know

The chat's daily Groq quota and per-visitor limit are the same as on a server
([README.md](README.md#limits-to-know)). Every visitor reaches nginx through the tunnel, so the
Worker passes each one's real address (`X-Visitor-IP`), and nginx limits each visitor
separately. nginx trusts that header only alongside the secret.
