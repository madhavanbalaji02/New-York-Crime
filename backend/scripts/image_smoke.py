"""Smoke test for the backend images (run inside the image, mounted read-only).

    docker run --rm -v "$PWD/backend/scripts:/smoke:ro" nyc-crime-backend:latest \
        python /smoke/image_smoke.py api
    docker run --rm -v "$PWD/backend/scripts:/smoke:ro" nyc-crime-backend-training:latest \
        python /smoke/image_smoke.py training

api:      the API imports and starts (GET /health) without any training package, as non-root.
training: the training/forecast modules and their packages import.
No database, object store or MLflow server is needed.
"""

import importlib
import importlib.util
import os
import subprocess
import sys
import time
import urllib.request

ML = ("mlflow", "lightgbm", "sklearn", "pyarrow")


def api() -> None:
    present = [p for p in ML if importlib.util.find_spec(p)]
    assert not present, f"training packages in the API image: {present}"
    importlib.import_module("nyc_crime_backend.main")
    assert os.getuid() != 0, "the API image runs as root"
    env = {**os.environ, "MINIO_ENDPOINT": "http://127.0.0.1:9", "PG_HOST": "127.0.0.1"}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "nyc_crime_backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        env=env,
    )
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1) as r:
                    assert r.status == 200 and b"ok" in r.read()
                    print("api image ok: starts, /health 200, no", ", ".join(ML))
                    return
            except OSError:
                time.sleep(0.5)
        raise SystemExit("the API did not answer /health within 30 s")
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def training() -> None:
    for p in (
        *ML,
        "nyc_crime_backend.ml.train",
        "nyc_crime_backend.ml.predict_daily",
        "nyc_crime_backend.ml.backtest",
        "nyc_crime_backend.ml.intervals",
    ):
        importlib.import_module(p)
    print("training image ok:", ", ".join(ML), "and nyc_crime_backend.ml import")


if __name__ == "__main__":
    {"api": api, "training": training}[sys.argv[1]]()
