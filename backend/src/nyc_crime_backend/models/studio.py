"""Read-only reference to studio_area_snapshot, owned by the pipeline's per-crime-type
forecast (airflow/nyc_crime_scripts/gold_ml/studio.py).

On its own MetaData() for the same reason as models/existing.py: Alembic's
autogenerate targets Base.metadata, and a partially-mapped pipeline-owned
table there could produce migrations that drop columns this API doesn't
happen to select. It also lives in a different database entirely
(nyc_crime_analytics), which Alembic never points at.
"""

from sqlalchemy import (
    TIMESTAMP,
    Column,
    Date,
    Float,
    Integer,
    MetaData,
    String,
    Table,
)

studio_metadata = MetaData()

studio_area_snapshot = Table(
    "studio_area_snapshot",
    studio_metadata,
    Column("area_type", String(20)),
    Column("area_id", String(10)),  # "14", "33", "BK0101"
    Column("area_name", String(100)),
    Column("crime_type", String(40)),
    Column("crime_type_kind", String(20)),
    Column("predicted_count", Float),
    Column("predicted_count_low", Float),
    Column("predicted_count_high", Float),
    Column("safety_score", Float),
    Column("top_crime_1", String(40)),
    Column("top_crime_2", String(40)),
    Column("top_crime_3", String(40)),
    Column("top_specific_crime_1", String(40)),
    Column("top_specific_crime_2", String(40)),
    Column("top_specific_crime_3", String(40)),
    Column("count_7d", Integer),
    Column("violent_count_7d", Integer),
    Column("prediction_date", Date),
    Column("target_date", Date),
    Column("process_date", Date),
    Column("model_name", String(100)),
    Column("model_version", String(20)),
    Column("run_id", String(64)),
    Column("source_prediction_ts", TIMESTAMP),
)
