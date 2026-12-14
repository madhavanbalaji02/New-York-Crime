"""The Iceberg lakehouse: one catalog, shared by Python (pyiceberg) and Spark.

    nyc.bronze.complaints_raw   every NYPD complaint record as published (strings), per source
    nyc.bronze.arrests_raw      every NYPD arrest record as published
    nyc.silver.complaints       cleaned, typed, mapped to crime types and to areas (Spark)
    nyc.silver.arrests
    nyc.gold.daily_area_counts  daily counts per area x crime type, the ML input (Spark)

The catalog is Iceberg's JDBC catalog in the Postgres database `iceberg_catalog`; table data and
metadata are Parquet/JSON files in the MinIO bucket `lakehouse`. pyiceberg's SqlCatalog and
Spark's JdbcCatalog read and write the same catalog tables, so the bronze tables written by the
Python ingest are ordinary Iceberg tables to Spark.

For tests and local runs without the Docker stack, ICEBERG_CATALOG_URI / ICEBERG_JDBC_URI and
ICEBERG_WAREHOUSE point both at a SQLite file and a local folder instead.
"""

from __future__ import annotations

import os

from nyc_crime_scripts.config import settings

CATALOG = "nyc"


def _s3_props() -> dict[str, str]:
    s = settings()
    return {
        "s3.endpoint": s.minio_endpoint,
        "s3.access-key-id": s.minio_access_key,
        "s3.secret-access-key": s.minio_secret_key,
        "s3.path-style-access": "true",
        "s3.region": "us-east-1",
    }


def warehouse() -> str:
    return os.environ.get("ICEBERG_WAREHOUSE") or settings().warehouse


def catalog():
    """pyiceberg catalog (bronze ingest, small reads)."""
    from pyiceberg.catalog.sql import SqlCatalog

    s = settings()
    uri = os.environ.get("ICEBERG_CATALOG_URI") or s.pg_url(s.iceberg_catalog_db)
    props = {"uri": uri, "warehouse": warehouse()}
    if warehouse().startswith("s3://"):
        props |= _s3_props()
    return SqlCatalog(CATALOG, **props)


def spark_session(app_name: str):
    """Spark session with the Iceberg catalog `nyc` as the default catalog.

    In the Docker image the Iceberg, AWS-bundle and Postgres JDBC jars sit in Spark's own jars
    folder (see airflow/Dockerfile), so they are on the driver's and every executor's
    classpath. SPARK_EXTRA_JARS adds jars for runs outside that image.
    """
    from pyspark.sql import SparkSession

    s = settings()
    prefix = f"spark.sql.catalog.{CATALOG}"
    jdbc_uri = os.environ.get("ICEBERG_JDBC_URI") or s.jdbc_url(s.iceberg_catalog_db)
    b = (
        SparkSession.builder.master(s.spark_master)
        .appName(app_name)
        .config("spark.sql.extensions",
                "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config(prefix, "org.apache.iceberg.spark.SparkCatalog")
        .config(f"{prefix}.catalog-impl", "org.apache.iceberg.jdbc.JdbcCatalog")
        .config(f"{prefix}.uri", jdbc_uri)
        .config(f"{prefix}.warehouse", warehouse())
        .config("spark.sql.defaultCatalog", CATALOG)
        .config("spark.sql.session.timeZone", "America/New_York")
        # NYPD times are New York wall-clock times with no zone. TIMESTAMP_NTZ keeps them
        # exactly as published all the way into Postgres' `timestamp` columns; the default
        # (zoned) type would shift them by the JVM's offset in the JDBC write.
        .config("spark.sql.timestampType", "TIMESTAMP_NTZ")
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.executor.memory", os.environ.get("SPARK_EXECUTOR_MEMORY", "2g"))
        # Arrow-backed pandas UDFs (the spatial join) need this on Java 17+.
        .config("spark.driver.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
        .config("spark.executor.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
    )
    if jdbc_uri.startswith("jdbc:postgresql"):
        b = b.config(f"{prefix}.jdbc.user", s.pg_user).config(f"{prefix}.jdbc.password",
                                                              s.pg_password)
    if warehouse().startswith("s3://"):
        b = b.config(f"{prefix}.io-impl", "org.apache.iceberg.aws.s3.S3FileIO")
        for key, value in _s3_props().items():
            b = b.config(f"{prefix}.{'client.region' if key == 's3.region' else key}", value)
    if os.environ.get("SPARK_DRIVER_HOST"):  # client mode against the cluster
        b = b.config("spark.driver.host", os.environ["SPARK_DRIVER_HOST"]).config(
            "spark.driver.bindAddress", "0.0.0.0")
    if os.environ.get("SPARK_EXTRA_JARS"):
        b = b.config("spark.jars", os.environ["SPARK_EXTRA_JARS"])
    return b.getOrCreate()
