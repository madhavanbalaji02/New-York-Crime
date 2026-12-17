"""Check the backend's rendered start command in every supported Compose combination.

The command must run migrations first and then `exec` uvicorn. With `exec`, uvicorn replaces
the shell as the container's main process and receives `docker stop`'s SIGTERM; without it the
shell ignores the signal and Docker kills the backend once the stop timeout runs out.

Run from infra/ with an .env present (CI copies .env.example):  python3 tests/check_backend_command.py
"""

import json
import os
import subprocess
import sys

EXPECTED = "alembic upgrade head && exec uvicorn nyc_crime_backend.main:app --host 0.0.0.0 --port 8000"

COMBINATIONS = [
    ["docker-compose.yml"],
    ["docker-compose.yml", "docker-compose.prod.yml"],
    ["docker-compose.yml", "docker-compose.cloudflare.yml"],
    ["docker-compose.yml", "proxmox/docker-compose.proxmox.yml"],
    [
        "docker-compose.yml",
        "docker-compose.cloudflare.yml",
        "proxmox/docker-compose.proxmox.yml",
        "proxmox/docker-compose.proxmox-tunnel.yml",
    ],
]

# Placeholders for the variables the overlays require; nothing here is a real value.
ENV = {
    **os.environ,
    "SITE_DOMAIN": "example.org",
    "CLOUDFLARE_TUNNEL_TOKEN": "x",
    "ORIGIN_SECRET": "x",
}
ENV.pop("COMPOSE_FILE", None)


def backend_command(files: list[str]) -> list[str]:
    args = ["docker", "compose"]
    for f in files:
        args += ["-f", f]
    out = subprocess.run(
        args + ["config", "--format", "json"],
        env=ENV,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)["services"]["backend"]["command"]


def main() -> int:
    failed = False
    for files in COMBINATIONS:
        cmd = backend_command(files)
        ok = cmd == ["sh", "-c", EXPECTED]
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} {' + '.join(files)}")
        if not ok:
            print(f"     expected: {['sh', '-c', EXPECTED]}\n     got:      {cmd}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
