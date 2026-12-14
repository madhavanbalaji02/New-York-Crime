from datetime import date, datetime

from sqlalchemy import CheckConstraint, DateTime, Float, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    """Mirrors the `predictions` table created by
    alembic/versions/0001_enable_postgis_pgvector_add_predictions.py.
    Does not touch the pipeline-owned crime_incidents table."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint(
            "geography_type IN ('precinct', 'council_district', 'neighborhood')",
            name="predictions_geography_type_check",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    date: Mapped[date]
    geography_id: Mapped[str] = mapped_column(String(10))
    geography_type: Mapped[str] = mapped_column(String(20))
    predicted_count: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ForecastInterval(Base):
    """How far real days landed from the forecast, measured by nyc_crime_backend.ml.intervals.
    Created by alembic/versions/0002_forecast_intervals.py.

    scope 'city': q_low/q_high are quantiles of actual / forecast for the city total.
    scope 'area': quantiles of (actual - forecast) / sqrt(forecast), pooled over every area of
    the granularity: one area's day is close to Poisson, so its spread scales with sqrt(count).
    """

    __tablename__ = "forecast_intervals"

    granularity: Mapped[str] = mapped_column(String(20), primary_key=True)
    scope: Mapped[str] = mapped_column(String(10), primary_key=True)
    q_low: Mapped[float] = mapped_column(Float)
    q_high: Mapped[float] = mapped_column(Float)
    coverage: Mapped[float] = mapped_column(Float)
    n: Mapped[int]
    origin_date: Mapped[date]
    horizon_days: Mapped[int]
    model_name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DataQualityCheck(Base):
    """One check's result in one run of nyc_crime_backend.quality.
    Created by alembic/versions/0003_data_quality_checks.py."""

    __tablename__ = "data_quality_checks"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    name: Mapped[str] = mapped_column(String(50))
    label: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(10))
    value: Mapped[float | None] = mapped_column(Float)
    detail: Mapped[str]
