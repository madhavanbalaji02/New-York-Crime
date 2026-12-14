"""add data_quality_checks: one row per check per pipeline run

Revision ID: 0003_data_quality_checks
Revises: 0002_forecast_intervals
Create Date: 2026-12-14

Written by nyc_crime_backend.quality. History is kept so a check can compare with the
previous run (the row count must not shrink). Idempotent like 0001.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003_data_quality_checks"
down_revision: str | Sequence[str] | None = "0002_forecast_intervals"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS data_quality_checks (
            id      serial PRIMARY KEY,
            run_at  timestamptz NOT NULL,
            name    varchar(50) NOT NULL,
            label   varchar(120) NOT NULL,
            status  varchar(10) NOT NULL CHECK (status IN ('pass', 'warn', 'fail')),
            value   double precision,
            detail  text NOT NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_dq_name_run ON data_quality_checks (name, run_at DESC)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS data_quality_checks")
