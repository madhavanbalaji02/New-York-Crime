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
