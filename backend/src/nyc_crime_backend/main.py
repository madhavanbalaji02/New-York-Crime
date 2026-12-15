from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from nyc_crime_backend.core import errors
from nyc_crime_backend.core.config import get_settings
from nyc_crime_backend.routers import (
    alerts,
    analytics,
    compstat,
    evaluation,
    health,
    place,
    quality,
    shootings,
    stats,
    studio,
    subway,
    trend,
)
from nyc_crime_backend.routers import map as map_router
from nyc_crime_backend.services import boundary_service

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    boundary_service.load_boundaries()
    yield


app = FastAPI(title="NYC Crime Backend", lifespan=lifespan)
errors.register(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analytics.router)
app.include_router(health.router)
app.include_router(stats.router)
app.include_router(map_router.router)
app.include_router(studio.router)
app.include_router(trend.router)
app.include_router(shootings.router)
app.include_router(subway.router)
app.include_router(place.router)
app.include_router(alerts.router)
app.include_router(quality.router)
app.include_router(compstat.router)
app.include_router(evaluation.router)
