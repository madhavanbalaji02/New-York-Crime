from functools import lru_cache
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Env var names match the pipeline's (airflow/nyc_crime_scripts/config.py) and
    infra/.env, so one .env serves the whole stack."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_user: str = "admin"
    pg_password: str = ""
    pg_db: str = "nyc_crime"

    # Separate database holding the per-crime-type forecasts (studio_area_snapshot),
    # written by the pipeline's gold_ml/studio.py. Same server, different DB — hence its
    # own engine in db/analytics_session.py rather than a second schema.
    nyc_analytics_db: str = "nyc_crime_analytics"

    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    # Boundary GeoJSON (precincts / council districts / neighborhoods) under boundaries/,
    # uploaded by the pipeline's boundaries.refresh_boundaries().
    minio_bucket: str = "nyc-crime-data"

    cors_origins: str = "http://localhost:5173"

    mlflow_tracking_uri: str = "http://localhost:5000"

    # How many days past today (New York time) predict_daily.py forecasts. NYPD publishes
    # quarterly, so the days between the last real data and today are forecast too, as
    # stepping stones. Override per run with the FORECAST_DAYS_AHEAD env var.
    forecast_days_ahead: int = Field(default=7, ge=1)

    @property
    def database_url(self) -> str:
        # quote_plus: the password may contain characters like '@' that are not valid
        # unescaped inside a URL's userinfo segment.
        user = quote_plus(self.pg_user)
        password = quote_plus(self.pg_password)
        return f"postgresql+psycopg://{user}:{password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"

    @property
    def nyc_analytics_database_url(self) -> str:
        user = quote_plus(self.pg_user)
        password = quote_plus(self.pg_password)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.pg_host}:{self.pg_port}/{self.nyc_analytics_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
