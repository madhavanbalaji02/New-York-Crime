# Dependency audit exceptions

CI audits every Python dependency set with `pip-audit`. When a known advisory has no fixed
release, it can be accepted for a short time in [audit_exceptions.toml](audit_exceptions.toml).
**An exception does not mean the vulnerability is fixed, or that the risk is zero.**

## How it works

`audit.py run` runs `pip-audit` with nothing ignored, then accepts a finding only if the package,
installed version, CVE and dependency set all match an active exception. It fails when:

- there is any other finding, including another CVE in the same package or the same CVE in
  another package;
- an exception has expired, lacks a field, or is wider than the pairs approved in `audit.py`;
- the package is gone or has another version, a fixed version is published, or the advisory is no
  longer reported;
- an `--allow` argument is not registered for that set, or a registered one is missing.

From its review date, an exception also prints a warning on every run.

| Dependency set | CI job | Exceptions |
|---|---|---|
| `backend-training` (`ml` extra: the training image) | backend | LightGBM, Pillow |
| `backend-all` (all extras and dev tools) | backend | LightGBM, Pillow |
| `airflow` | airflow | LightGBM |
| Backend API | backend | none: plain `pip-audit` |
| Chat service | rag | none: plain `pip-audit` |
| Frontend | frontend | none: `npm audit` |

These audits read the lockfiles. The Airflow image installs its packages with pip, unpinned, and
the MLflow server image brings its own; neither image is audited in CI.

## Active exceptions

| | LightGBM 4.7.0 | Pillow 13.0.0 |
|---|---|---|
| Advisory | [CVE-2026-92786](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5) | [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) |
| Flaw | Out-of-bounds write in SHAP prediction on a crafted text model | Crash in `ImageMath` integer divide or modulo of INT32_MIN by -1 |
| Reachable here? | No SHAP or `pred_contrib` call and no model upload | No image processing, TIFF ingestion or `ImageMath` call |
| Installed through | Direct dependency | `mlflow` → `matplotlib` → `pillow` |
| Fixed release on 2026-12-23 | None; [pull request #7366](https://github.com/lightgbm-org/LightGBM/pull/7366) is open | None; merged for 13.1.0, milestone 2027-01-02 |
| Next review | 2027-01-08 | 2027-01-03 |
| Last valid day | 2027-01-31 | 2027-01-09 |

**What remains.** LightGBM parses stored models before every daily forecast. They come from this
project's own training, but MLflow has no authentication and a model is not checked before it is
loaded. Anyone who can write to MLflow or its MinIO bucket (a process on the host or a container
on the Compose network) could replace a model. MLflow models can also carry code that runs on
loading, so that risk exists with or without this CVE.

## Follow-ups

Not done here; each needs its own change.

1. **MLflow access:** require authentication, or move MLflow and MinIO to a network only the
   training and Airflow containers can reach.
2. **Model integrity:** record a SHA-256 of each model's files at training time, outside MLflow,
   and check it in `load_champion` before loading.
3. **Pillow:** when 13.1.0 is released, run `uv lock --upgrade-package pillow` in `backend/` and
   remove the exception.
4. **LightGBM:** when a fixed release exists, upgrade it in `backend/` and `airflow/`, rebuild
   both images and remove the exception.

## Changing an exception

- **Remove:** delete its entry, its pair in `APPROVED` (`audit.py`), its `--allow` arguments in
  `.github/workflows/ci.yml` and its column above. A set with no exceptions goes back to plain
  `pip-audit`.
- **Extend:** repeat the analysis first, then update `created`, `next_review` and `expires` in a
  reviewed pull request that says why. An exception lasts at most 45 days.

```bash
python3 security/audit.py validate
python3 -m unittest discover -s security
```
