# Running the stack on a Proxmox VM

The whole stack on one Ubuntu VM on a home Proxmox server, so the site keeps running when the
laptop is off. The public site stays where it is (a Cloudflare Worker); only the origin behind
the Cloudflare Tunnel moves to the VM.

```
Visitor → Cloudflare Worker (nyccrime.fyi) → Cloudflare Tunnel → cloudflared on the VM
        → nginx :8081 (nyc_crime_frontend, only requests carrying ORIGIN_SECRET)
        → backend (FastAPI), rag (chat)
```

Nothing on the VM is reachable from the internet: the tunnel connects outward, every Docker
port is published on `127.0.0.1`, and the firewall admits only SSH from the LAN.

## The VM

| | |
|---|---|
| OS | Ubuntu Server 24.04 LTS, amd64, from the Ubuntu cloud image with cloud-init |
| CPU | 4 vCPUs, CPU type `host`, 1 socket |
| Memory | 16 GB fixed (ballooning off), plus an 8 GB swap file |
| Disk | 100 GB on `local-lvm`, VirtIO SCSI single, discard + SSD emulation + IO thread |
| Network | VirtIO on `vmbr0`, DHCP (reserve the address for the VM's MAC in the router) |
| Login | user `ubuntu`, SSH key only; password and root login are off |
| Extras | QEMU guest agent, start at boot |

Proxmox commands used to create it (`<vmid>`, `<pubkey>` are yours):

```bash
cd /var/lib/vz/import
wget -nv https://cloud-images.ubuntu.com/releases/noble/release/ubuntu-24.04-server-cloudimg-amd64.img
wget -nv -O ubuntu-24.04-SHA256SUMS https://cloud-images.ubuntu.com/releases/noble/release/SHA256SUMS
grep ' \*\?ubuntu-24.04-server-cloudimg-amd64.img$' ubuntu-24.04-SHA256SUMS | sha256sum -c -

qm create <vmid> --name nyc-crime-server --ostype l26 \
  --cpu host --sockets 1 --cores 4 --memory 16384 --balloon 0 \
  --scsihw virtio-scsi-single \
  --scsi0 local-lvm:0,import-from=/var/lib/vz/import/ubuntu-24.04-server-cloudimg-amd64.img,discard=on,ssd=1,iothread=1 \
  --ide2 local-lvm:cloudinit --boot order=scsi0 \
  --net0 virtio,bridge=vmbr0 --serial0 socket --vga serial0 \
  --agent enabled=1,fstrim_cloned_disks=1 --onboot 1 \
  --ciuser ubuntu --sshkeys <pubkey> --ipconfig0 ip=dhcp
qm disk resize <vmid> scsi0 100G
qm start <vmid>
```

## One-time setup inside the VM

Run once, as `ubuntu` over SSH. `<lan-cidr>` is your home network, such as `192.168.0.0/24`.

```bash
# Guest agent (Proxmox reads the VM's IP and freezes the disk for snapshots through it)
sudo apt-get update && sudo apt-get install -y qemu-guest-agent && sudo systemctl start qemu-guest-agent

# Firewall: SSH from the LAN only; everything else inbound is dropped (IPv4 and IPv6)
sudo ufw allow from <lan-cidr> to any port 22 proto tcp comment "SSH from LAN only"
sudo ufw default deny incoming && sudo ufw default allow outgoing && sudo ufw default deny routed
sudo ufw --force enable

# Docker Engine + Compose v2 from Docker's signed apt repository
# (https://docs.docker.com/engine/install/ubuntu/), then:
sudo usermod -aG docker ubuntu

# Docker: rotated logs, and published ports default to 127.0.0.1
echo '{"log-driver":"local","log-opts":{"max-size":"20m","max-file":"3"},"ip":"127.0.0.1"}' \
  | sudo tee /etc/docker/daemon.json
sudo dockerd --validate --config-file /etc/docker/daemon.json && sudo systemctl restart docker

# 8 GB swap for the nightly training peaks
sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-nyc-crime.conf && sudo sysctl --system
```

Docker publishes ports with its own firewall rules, ahead of UFW: a port published on
`0.0.0.0` would be reachable from the LAN whatever UFW says. That is why every port in
`docker-compose.yml` names `127.0.0.1`, and why `daemon.json` makes it the default.

## Compose files

From `infra/`:

| Stage | `COMPOSE_FILE` in `infra/.env` |
|---|---|
| Before the cutover (no tunnel) | `docker-compose.yml:proxmox/docker-compose.proxmox.yml` |
| After the cutover | `docker-compose.yml:docker-compose.cloudflare.yml:proxmox/docker-compose.proxmox.yml:proxmox/docker-compose.proxmox-tunnel.yml` |

`docker-compose.proxmox.yml` caps each container's memory, runs MLflow with one worker,
gives the Spark worker 3 GB and switches the embeddings server to its Intel image
(`text-embeddings-inference:cpu-1.9`; the `cpu-arm64` tag has no amd64 build).

| Container | Memory cap |
|---|---|
| airflow-scheduler (Spark driver, LightGBM) | 6 GB |
| spark-worker | 5 GB |
| neo4j | 3 GB |
| postgres | 2 GB |
| embeddings | 1.5 GB |
| airflow-apiserver, airflow-dag-processor, airflow-init, spark-master, mlflow, minio, backend, rag | 1 GB each |
| airflow-triggerer | 768 MB |
| neo4j-mcp, frontend, cloudflared | 256 MB each |

## `infra/.env` on the server

Start from the Mac's `infra/.env` (same database passwords and Airflow Fernet key, so restored
data still opens). Drop `CLOUDFLARE_API_TOKEN` (only the Mac's setup scripts use it),
`CLOUDFLARE_TUNNEL_TOKEN` and `ORIGIN_SECRET` (added back at the cutover), and `TEI_IMAGE`
(the overlay picks the Intel image). Then set:

```
COMPOSE_FILE=docker-compose.yml:proxmox/docker-compose.proxmox.yml
DOCKER_GID=<output of: getent group docker | cut -d: -f3>
SPARK_WORKER_MEMORY=3g
MLFLOW_WORKERS=1
```

The file is mode 600, owned by `ubuntu`, and never committed.

## Deploy and update

```bash
git clone --branch <branch> https://github.com/madhavanbalaji02/New-York-Crime.git ~/New-York-Crime
# copy infra/.env (above), then:
cd ~/New-York-Crime/infra
docker compose build
docker compose up -d
docker compose ps
```

Update: `git pull && docker compose build && docker compose up -d`.

## Checks

From the Mac, through SSH (nothing is published to the LAN):

```bash
ssh -N -L 18080:127.0.0.1:8080 ubuntu@<vm-ip> &
curl -fsS http://localhost:18080/ >/dev/null && echo site ok
curl -fsS http://localhost:18080/api/health
curl -fsS http://localhost:18080/rag-api/health
ssh ubuntu@<vm-ip> "sudo ss -lntp | grep -v '127.0.0' "   # expect only :22
```

Admin UIs the same way: Airflow `-L 8088:127.0.0.1:8088`, MLflow `5000`, MinIO console
`9001`, Neo4j `7474` and `7687`, Spark `8081`.

## Data

The containers start with empty databases. Either restore the Mac's data (Postgres as a
`pg_dumpall` dump, because its data files are not guaranteed portable from ARM to Intel;
Neo4j and MinIO as volume copies with `deploy/snapshot.sh` and `deploy/restore.sh`), or run
`nyc_crime_bronze_etl` in Airflow and let the pipeline rebuild everything (hours).

## Cutover and rollback

The tunnel must never run on both machines: Cloudflare would split traffic between them.

1. On the Mac: `docker compose stop cloudflared`.
2. On the VM: add `CLOUDFLARE_TUNNEL_TOKEN` to `infra/.env`, switch `COMPOSE_FILE` to the
   after-cutover value, then `docker compose up -d`.
3. Check `https://nyccrime.fyi`. No DNS change: `origin.nyccrime.fyi` points at the tunnel,
   not at a machine.

Rollback: `docker compose stop cloudflared` on the VM, `docker compose start cloudflared` on the
Mac.

## Snapshots

Take a Proxmox snapshot of the VM before each risky change (`qm snapshot <vmid> <name>`).
`baseline-ubuntu-agent` is the VM before Docker was installed.

## Troubleshooting

- **A container keeps restarting with exit code 137**: it hit its memory cap. `docker stats`
  shows which; raise that cap in `docker-compose.proxmox.yml`.
- **Spark job waits for resources**: `SPARK_EXECUTOR_MEMORY` in `.env` is above the worker's
  3 GB.
- **DockerOperator tasks fail with "permission denied" on docker.sock**: `DOCKER_GID` in
  `.env` doesn't match `getent group docker`.
- **The VM's address changed**: reserve it for the VM's MAC in the router's DHCP settings.
