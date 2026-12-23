# Deviations from the locked specification (LOCK.sha256, digest f0ecdd30…)
1. 2026-12-23: run_all.sh ran nothing, because macOS xargs refuses replacement lines over 255 bytes. No origin ran and no result existed or was seen.
   run_all_v2.sh runs the same jobs in the same order. SPEC.md, the models and the scoring code are unchanged.
