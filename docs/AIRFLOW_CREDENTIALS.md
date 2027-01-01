# Airflow and the pipeline's passwords

## What was wrong
Two pipelines, `nyc_crime_predict_daily` and `nyc_crime_neo4j_sync`, start containers that need a
password. They passed it in `DockerOperator`'s `environment`, and Airflow saves an operator's
arguments in the serialized DAG. Three passwords were stored this way in Airflow's own database:
PostgreSQL, MinIO and Neo4j. `environment` is also a template field, which Airflow saves again for
every run as rendered templates. On the live server those copies were already masked (`***`) before
this fix, so the readable copies were the ones in the serialized DAGs.

**Historical exposure.** Every full backup of that database made before this fix holds the three
passwords. A search for the actual values found copies only on machines the owner controls. None
were found in Git history, pull requests, the website, or task and service logs. Machine snapshots
were not opened and should be treated as holding them. The three services accept connections only
from inside the server.

**This change does not undo that.** It stops new copies. The old ones lose their value only when the
passwords are changed.

## How it works now
| Where a password could be saved | What prevents it |
|---|---|
| Task settings, rendered templates, serialized DAG | A DAG names the variables in `secret_env`. `SecretDockerOperator` (`docker_task.py`) reads the values from the worker's environment when the task runs and forgets them after. It refuses a secret in `environment` |
| XCom (a task's result) | The container's last line of output is cleaned before Airflow stores it |
| Logs, including error messages | Every DAG file calls `mask_environment_secrets()` (`task_secrets.py`), so Airflow writes `***`, also for the form a password takes inside a URL |

Limits: results of Python tasks are not cleaned (today they return counts and ids). Values under 8
characters are not hidden in logs, unless `secret_env` names them. A password that is split or
encoded in another way is not recognised.

## Tests
- `airflow/tests/test_task_secrets.py`: reads every DAG file and fails if an operator argument names
  a secret.
- `airflow/tests_runtime/`: runs the two DAGs on a real Airflow with made-up passwords and containers
  that print them on purpose, once succeeding and once failing. No password may be in any file
  Airflow wrote. A task written the old way runs beside them and must be found.

## Changing the passwords (separate, not done here)
Needs its own approval and a maintenance window. Deploy this fix first, or the new passwords are
stored again.

1. Check that no pipeline is running. Pause the pipelines and the backup job. Make a verified backup.
2. Create three random passwords on the server, letters and digits only, in a new settings file.
   Never print them or put them on a command line.
3. PostgreSQL: change it in the running database, sending only the SCRAM hash.
4. Neo4j: change it in the running database. `NEO4J_AUTH` is read only at the very first start.
5. Put the settings file in place. Recreate PostgreSQL, MinIO (which takes its new password now) and
   Neo4j; then MLflow, the backend and the Neo4j gateway; then Airflow and the Spark worker.
6. Check that each new password works and each old one is refused, that the site and the next nightly
   forecast work, and that Airflow's database holds none of the new values.
7. To go back: restore the old settings file, the saved PostgreSQL hash and the old Neo4j password,
   then recreate the same services.

Old backups stay as they are. Deleting any of them is a separate decision.
