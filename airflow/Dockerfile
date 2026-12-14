# Airflow 3 + Spark in one image. The same image runs the Airflow services AND the Spark
# master/worker (infra/docker-compose.yml), so the driver (inside the Airflow scheduler, client
# mode) and the executors share one Python, one PySpark and one set of jars.
FROM apache/airflow:3.4.0-python3.12

USER root
# libgomp1: the OpenMP runtime LightGBM loads (gold_ml's studio models).
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless procps curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sfn "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java
ENV JAVA_HOME=/opt/java

USER airflow
# apache-airflow is pinned in the same install so pip cannot up/downgrade it. The Spark provider
# pulls in pyspark-client, which writes into the same pyspark/ package: it must match pyspark exactly.
# skops: MLflow 3 saves scikit-learn-API models (the studio's LightGBM) in skops format, and
# mlflow-skinny doesn't bring it; same version as the backend's lockfile. pypdf reads NYPD's
# weekly CompStat PDFs (nyc_crime_scripts/compstat.py).
RUN pip install --no-cache-dir \
      "apache-airflow==${AIRFLOW_VERSION}" \
      apache-airflow-providers-apache-spark \
      apache-airflow-providers-docker \
      pyspark==4.1.4 pyspark-client==4.1.4 \
      "pyiceberg[pyarrow,sql-postgres]==0.12.0" \
      pandas numpy pyarrow shapely requests boto3 "psycopg[binary]" neo4j \
      "lightgbm[scikit-learn]" holidays mlflow-skinny==3.18.1 skops==0.16.0 \
      "pypdf>=5"

# Iceberg runtime, its AWS bundle (S3FileIO for MinIO) and the Postgres JDBC driver, dropped
# into PySpark's own jars folder so they are on every driver and executor classpath.
ARG MAVEN=https://repo1.maven.org/maven2
RUN JARS="$(python -c 'import os, pyspark; print(os.path.join(os.path.dirname(pyspark.__file__), "jars"))')" \
    && curl -fsSL -o "$JARS/iceberg-spark-runtime-4.1_2.13-1.12.0.jar" \
         "$MAVEN/org/apache/iceberg/iceberg-spark-runtime-4.1_2.13/1.12.0/iceberg-spark-runtime-4.1_2.13-1.12.0.jar" \
    && curl -fsSL -o "$JARS/iceberg-aws-bundle-1.12.0.jar" \
         "$MAVEN/org/apache/iceberg/iceberg-aws-bundle/1.12.0/iceberg-aws-bundle-1.12.0.jar" \
    && curl -fsSL -o "$JARS/postgresql-42.7.15.jar" \
         "$MAVEN/org/postgresql/postgresql/42.7.15/postgresql-42.7.15.jar"

# The project (dags/ + nyc_crime_scripts/) is bind-mounted here by compose; copied too so the
# image also works on its own.
COPY --chown=airflow:root dags /opt/airflow/project/dags
COPY --chown=airflow:root nyc_crime_scripts /opt/airflow/project/nyc_crime_scripts
ENV PYTHONPATH=/opt/airflow/project \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/project/dags \
    PYSPARK_PYTHON=python \
    PYSPARK_DRIVER_PYTHON=python
