# 2026-12-19: Proxmox host went offline and restarted

| | |
|---|---|
| Duration | about 16:57 – 17:48 UTC (11:57 – 12:48 New York time); about 51 minutes |
| Impact | The origin (VM 101) was unreachable. Through the Worker, `/api` and `/rag-api` returned 503 ("The data server is offline"); static pages, served by the Cloudflare Worker, stayed up |
| Component | The Proxmox host (a Dell OptiPlex 7050) and both guests on it, including VM 101 |
| Data | No loss found. Postgres ran its normal crash recovery; no Airflow task was running |
| Classification | Abrupt host power loss or hard reset. The trigger is **not proven** |
| Status | Recovered without intervention on the VM. The host was powered back on at the console |

All times are UTC. New York was on EST (UTC−5). The host's clock zone,
America/Indiana/Indianapolis, has the same offset in December.

## Timeline

| UTC | New York | Event | Source |
|---|---|---|---|
| 14:00:02 | 09:00:02 | Last Airflow run finishes (`compstat_weekly`, success). No task ran after this | Airflow metadata |
| 16:17:01 | 11:17:01 | Last entry in the host's journal: the hourly cron job. The host logs rarely, so this is not the time it stopped | host `journalctl -b -1` |
| 16:50:03 | 11:50:03 | Last 10-minute `sar` sample on VM 101; the 17:00 sample is missing | VM `/var/log/sysstat` |
| 16:53:49 | 11:53:49 | Worker version d561f350 (PR #35) deployed | Wrangler |
| 16:55:01 | 11:55:01 | Last entry in VM 101's journal (a routine `sysstat` cron job) | VM `journalctl -b -1` |
| about 16:56:35 | about 11:56:35 | Last healthy evidence: browser checks of the public site load pages with no API errors. Partway through, four page loads from the operator's laptop fail | release session log |
| 16:59:17 | 11:59:17 | First failure: SSH to VM 101 hangs | release session log |
| 17:02:52 – 17:03:19 | 12:02:52 – 12:03:19 | SSH to the VM times out; ping gets no reply; `/api/*` and `/rag-api/*` return 503 through the Worker. The laptop is on a phone hotspot | release session log |
| 17:09 – 17:39 | 12:09 – 12:39 | Host and VM unreachable. From 17:26 the laptop is back on the home LAN; ARP for the host and the VM stays incomplete, and no Proxmox MAC address is seen on the LAN | release session log |
| 17:47:46 | 12:47:46 | Proxmox host boots (`last -x`). Its previous boot ends in `crash`; no shutdown was recorded | host `last -x` |
| 17:48:02 – 17:48:05 | 12:48:02 – 12:48:05 | `pve-guests` starts VM 100, then VM 101 (both `onboot: 1`) | host journal |
| 17:48:10 | 12:48:10 | VM 101 kernel boot | VM `uptime -s` |
| 17:48:18 | 12:48:18 | VM gets its DHCP lease | `systemd-networkd` |
| 17:48:19 – 17:48:20 | 12:48:19 – 12:48:20 | `containerd` and Docker start | VM journal |
| 17:48:23 | 12:48:23 | All 16 long-running containers start through `restart: unless-stopped` | `docker inspect` |
| 17:48:25 | 12:48:25 | Postgres: "database system was not properly shut down; automatic recovery in progress"; redo takes 0.01 s; ready to accept connections | postgres log |
| 17:48:25 – 17:48:27 | 12:48:25 – 12:48:27 | Cloudflare Tunnel registers its four connections | cloudflared log |
| 17:48:34 – 17:48:35 | 12:48:34 – 12:48:35 | The chat service starts one second before the embeddings server is ready, logs one failed embedding-model check, then reports ready | rag and embeddings logs |
| 17:48:56 | 12:48:56 | Neo4j started | neo4j log |
| 17:50:07 | 12:50:07 | First successful public health check observed: `/rag-api/health/live` 200 through the Worker. Nobody checked between 17:39 and 17:50, so service may have returned slightly earlier | release session log |

## Evidence

**Host.**

- `last -x` shows the previous boot ending in `crash`. That boot ran from 2026-12-06.
- The previous boot's journal has no shutdown sequence: no `Stopping`, no
  `shutdown.target` and no `Journal stopped`. Its last lines are routine hourly cron entries.
- That boot has no kernel panic, NMI, watchdog, machine-check, thermal, ACPI power, OOM,
  disk-error or NIC-reset message.
- `apt-daily-upgrade` ran at 11:04 UTC and changed nothing.
  `unattended-upgrades` is not installed. The last package change was on 2026-12-09.
- The Proxmox task log has no stop, shutdown or reboot task for either guest.
- The current boot's only errors are two routine startup messages.
- `fsck.fat` on the EFI partition reports that its boot sector differs from the backup
  (offset 65, the "dirty" flag) and does not fix it. This is what an unclean stop leaves behind.

**VM 101.**

- `last -x` records no shutdown. The previous boot's journal also ends without one: the only
  `shutdown.target` line belongs to an SSH user session that closed at 16:52:53.
- The VM's kernel logged no errors and no OOM kills.
- Postgres needed crash recovery, which is consistent with the VM losing power along with
  the host.

**Disk and hardware, read after the restart.**

- The SATA SSD passes SMART:
  - no reallocated, pending or uncorrectable sectors;
  - no CRC errors;
  - no logged errors.
- The disk reads 30 °C. The CPU and board sensors read 28–44 °C.
- The root filesystem is 9% used.
- `nic0` shows no errors or drops, and the link has not dropped since the boot.

**Operator's network.**

- During the same minutes, the operator's laptop on the same home network lost its connection
  and switched to a phone hotspot.
- Cloudflare served the static pages throughout, but the laptop could not load four of them
  at about 16:56:35.

## Classification

**Host power loss or hard reset: medium confidence. The trigger is not proven.**

**What the evidence shows:**

- The host and VM 101 both stopped without any shutdown sequence.
- Neither logged a reason.
- The host came back only when it was powered on again, about 51 minutes later. The guests
  then started on their own.

**What it rules out, as far as the logs reach:**

- A graceful or manual reboot.
- An unattended upgrade.
- A logged kernel panic, watchdog or thermal shutdown.
- A storage failure.
- A network-only outage: the host rebooted, which a network fault alone would not cause.

**What it suggests but does not prove:**

- The host and the laptop's home network failed at the same moment. A power interruption at
  the site would explain both; a fault inside the host alone would not take down the laptop's
  network.
- A hang the kernel could not log would also leave no trace, so it cannot be excluded. It
  would still need a person to power-cycle the machine, which matches the recovery.
- The journal is written to disk in batches. The last few minutes before a sudden stop can be
  lost, so "no message" is weaker evidence than a message.

## Related history

- The host's 2026-12-06 boot also ended in `crash`, with no shutdown sequence. The host was
  down from about 23:27 UTC (18:27 New York time) until 03:51 UTC on 2026-12-07.
- From 2026-12-11 23:26 UTC to 2026-12-12, `nic0` (e1000e) dropped its link 38 times. The longest
  drop lasted two hours: 2026-12-12 16:08 – 18:15 UTC. None occurred on 2026-12-19.

These may be unrelated. They make two abrupt stops in two weeks, and they point at power and
cabling as the first things to check.

## Recovery

- No one touched the VM, Docker, the databases or Airflow to recover.
- Every container came back with the same container ID and image.
- Postgres and Neo4j recovered on their own.
- The evaluation and backtest DAGs stayed paused, and no new Airflow run started.

## Follow-ups (not done here)

1. Check what powers the host:
   - Is it on a UPS?
   - Is it on a shared power strip or circuit?
   - Did the router lose power at the same time?
2. In the OptiPlex BIOS, set "AC power recovery" to **On** (or "Last state"). The host then
   starts by itself when power returns instead of waiting for someone to press the button.
3. Reseat or replace the host's Ethernet cable and check the switch port. This addresses the
   2026-12-11/12 link drops.
4. Add an outside uptime check that alerts on `/rag-api/health/live`. This outage was found
   only because a release was in progress.
5. Make the chat service wait for the embeddings server at start-up. On 2026-12-19 it logged
   one failed check and then recovered on its own.
