"""add forecast_intervals: the error spread that turns a point forecast into a likely range

Revision ID: 0002_forecast_intervals
Revises: 0001_predictions
Create Date: 2026-12-14

Written by nyc_crime_backend.ml.intervals. Idempotent like 0001.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_forecast_intervals"
down_revision: str | Sequence[str] | None = "0001_predictions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS forecast_intervals (
            granularity  varchar(20) NOT NULL,
            scope        varchar(10) NOT NULL CHECK (scope IN ('city', 'area')),
            q_low        double precision NOT NULL,
            q_high       double precision NOT NULL,
            coverage     double precision NOT NULL,
            n            integer NOT NULL,
            origin_date  date NOT NULL,
            horizon_days integer NOT NULL,
            model_name   varchar(100) NOT NULL,
            created_at   timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (granularity, scope)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS forecast_intervals")
