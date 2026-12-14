"""Turn "the pipeline hasn't loaded this yet" into a clear 503 instead of a 500.

The crime tables (crime_incidents, the area tables, the analytics database's tables) are
created by the Airflow pipeline's load_postgres step, not by this service's migrations. Until
the first nyc_crime_bronze_etl run gets that far, every query against them fails with
Postgres' undefined_table error. That is an expected state of a fresh install, so the API says
so, and the website shows it as "still loading" rather than as a failure.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DBAPIError

log = logging.getLogger(__name__)

# undefined_table, invalid_catalog_name (database does not exist)
NOT_LOADED_SQLSTATES = {"42P01", "3D000"}
DATA_NOT_LOADED = "data_not_loaded"
DATA_NOT_LOADED_DETAIL = (
    "The crime data is still loading. The nyc_crime_bronze_etl pipeline hasn't finished its "
    "first run yet; this page will work once it has."
)
RETRY_AFTER_SECONDS = 300


def _sqlstate(exc: DBAPIError) -> str | None:
    return getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)


async def database_error_handler(request: Request, exc: DBAPIError) -> JSONResponse:
    if _sqlstate(exc) in NOT_LOADED_SQLSTATES:
        log.info(
            "%s %s: data not loaded yet (%s)",
            request.method,
            request.url.path,
            str(exc.orig).splitlines()[0],
        )
        return JSONResponse(
            status_code=503,
            content={"code": DATA_NOT_LOADED, "detail": DATA_NOT_LOADED_DETAIL},
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    log.error("database error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


def register(app: FastAPI) -> None:
    app.add_exception_handler(DBAPIError, database_error_handler)
