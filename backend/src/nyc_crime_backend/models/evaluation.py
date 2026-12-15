"""Read-only reference to model_evaluation, owned by the pipeline
(airflow/nyc_crime_scripts/gold_ml/evaluation.py): the per-crime-type forecast scored against
two baselines on held-out days. In the nyc_crime_analytics database, on its own MetaData for
the same reasons as models/studio.py.
"""

from sqlalchemy import TIMESTAMP, Column, Date, Float, Integer, MetaData, String, Table

evaluation_metadata = MetaData()

model_evaluation = Table(
    "model_evaluation",
    evaluation_metadata,
    Column("area_type", String(20)),
    Column("process_date", Date),
    Column("model", String(30)),  # seasonal_naive | poisson_glm | lightgbm
    Column("series_scope", String(10)),  # all | total
    Column("horizon", String(10)),  # all | 1-7 | 8-28 | 29+
    Column("n", Integer),
    Column("mae", Float),
    Column("wape", Float),
    Column("coverage", Float),  # share inside the 80% interval; None without an interval
    Column("holdout_start", Date),
    Column("holdout_end", Date),
    Column("evaluated_at", TIMESTAMP(timezone=True)),
)
