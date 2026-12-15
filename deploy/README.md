# Putting the site online for free

The whole stack (pipeline, databases, models, chat, website) runs on one free Oracle Cloud
server, with a free domain and free HTTPS. Total cost: $0.

| Piece | Free option | Why it fits |
|---|---|---|
| Server | Oracle Cloud **Always Free**, Ampere A1 (ARM): up to 4 cores, 24 GB RAM, 200 GB disk | The stack idles at about 9 GB. ARM is the same architecture as an Apple-silicon Mac, so every image works unchanged |
| Domain | [DuckDNS](https://www.duckdns.org) subdomain, e.g. `nyc-crime.duckdns.org` | Free, never expires |
| HTTPS | Caddy with a Let's Encrypt certificate (`infra/docker-compose.prod.yml`) | Automatic, renews itself |
| Chat model | Groq free tier (your existing key) | See *Limits* below |

Prefer Cloudflare? [cloudflare.md](cloudflare.md) serves the website from Cloudflare Workers,
deployed by GitHub Actions, and reaches the data through a Cloudflare Tunnel.

You do steps 1–3 by hand in a browser. Everything after that is copy-paste.

## 1. Create the server

1. Sign up at [cloud.oracle.com](https://cloud.oracle.com). A card is asked for to verify
   identity; Always Free resources are never charged. **Your home region is permanent**:
   pick one near you. If a region says it is out of A1 capacity, try another availability
   domain, or try again later.
2. *Compute → Instances → Create instance*:
   - **Image:** Canonical Ubuntu 24.04 (the aarch64 build is picked automatically for A1).
   - **Shape:** *Ampere* → `VM.Standard.A1.Flex`, **4 OCPUs, 24 GB memory**.
   - **SSH keys:** upload your public key (`~/.ssh/id_ed25519.pub`; create one with
     `ssh-keygen -t ed25519` if you have none).
   - **Boot volume:** 150 GB (the free allowance is 200 GB in total).
3. Note the instance's **public IP address**.

## 2. Open ports 80 and 443

Oracle blocks web traffic twice. Open both:

1. **Cloud firewall:** instance page → its subnet → *Security list* → *Add ingress rules*:
   source `0.0.0.0/0`, TCP, destination port `80`; then the same for `443`.
2. **Server firewall** (Oracle's Ubuntu image ships with restrictive iptables rules):

   ```sh
   ssh ubuntu@YOUR_IP
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

## 3. Get a free domain

Sign in at [duckdns.org](https://www.duckdns.org), add a subdomain (for example `nyc-crime`)
and set its IP to the server's public IP. Within a minute `nyc-crime.duckdns.org` points at
your server.

## 4. Install Docker and get the code

On the server:

```sh
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker ubuntu
exit                      # log out and back in so the docker group applies
ssh ubuntu@YOUR_IP
git clone https://github.com/madhavanbalaji02/New-York-Crime.git
```

## 5. Copy your secrets

The passwords and API keys in `infra/.env` are not in the repository. From your Mac:

```sh
scp infra/.env ubuntu@YOUR_IP:New-York-Crime/infra/.env
```

Then on the server, add the two server-only settings to `New-York-Crime/infra/.env`:

```sh
echo "SITE_DOMAIN=nyc-crime.duckdns.org" >> New-York-Crime/infra/.env
echo "DOCKER_GID=$(getent group docker | cut -d: -f3)" >> New-York-Crime/infra/.env
```

`DOCKER_GID` lets the nightly pipeline start the forecasting tasks.

## 6. Move the data

Copying the data you already have takes minutes. Rebuilding it on the server would mean
re-downloading 10 million records and retraining, which takes hours.

On your Mac (this stops the local stack for a few minutes, then starts it again):

```sh
deploy/snapshot.sh
scp -r deploy/snapshot ubuntu@YOUR_IP:New-York-Crime/deploy/
```

On the server:

```sh
cd New-York-Crime
deploy/restore.sh
```

The snapshot holds your data and database password hashes. It is git-ignored; delete
`deploy/snapshot/` on both machines once the site is up.

## 7. Start the site

```sh
cd ~/New-York-Crime/infra
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

The first build takes 10–20 minutes on the A1 server. Then open
`https://nyc-crime.duckdns.org`: Caddy fetches the certificate on the first visit, which can
take a few seconds.

From then on, Airflow on the server runs the nightly pipeline itself: new NYPD releases,
forecasts, data-quality checks.

## Day to day

**Update the code** after pushing changes:

```sh
cd ~/New-York-Crime && git pull
cd infra && docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

**Admin pages** (Airflow, MinIO, Neo4j, MLflow) are not public. Reach them through an SSH
tunnel, then open them on your Mac as if they were local:

```sh
ssh -L 8088:localhost:8088 -L 9001:localhost:9001 -L 7474:localhost:7474 \
    -L 5000:localhost:5000 ubuntu@YOUR_IP
# Airflow http://localhost:8088 · MinIO http://localhost:9001
# Neo4j http://localhost:7474 · MLflow http://localhost:5000
```

**Back up** the server the same way you moved the data: `deploy/snapshot.sh` on the server
writes `deploy/snapshot/`, which you can `scp` home.

## Limits to know

- **Chat quota.** Groq's free tier allows 100 requests a day per model, counted over a
  rolling 24 hours, for the whole site. One chat question takes 3 to 5 requests. When
  gpt-oss-120b runs out, the chat switches to gpt-oss-20b, which has its own 100 a day
  (`GROQ_FALLBACK_MODELS`). That makes roughly 40 to 60 questions a day in total. Past that
  the chat says how long until it works again; everything else on the site keeps working.
  Each visitor can ask 5 questions at once, then one every 20 seconds
  (`frontend/nginx.conf`). That stops bursts, but one determined visitor could still use up
  the day's quota in about 20 minutes.
- **Idle servers.** Oracle can reclaim an Always Free server that is idle for a week (low CPU,
  network *and* memory use). This stack keeps memory well above that threshold, so it stays.
- **Questions are logged.** If Langfuse keys are set in `.env`, chat questions are recorded
  for review. The chat page already tells visitors to skip personal information.
