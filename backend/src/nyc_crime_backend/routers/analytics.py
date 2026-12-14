from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.analytics import AnalyticsResponse, DemographicsResponse
from nyc_crime_backend.services import analytics_service, demographics_service

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("", response_model=AnalyticsResponse)
async def get_analytics(
    start_year: int = Query(default=2020, description="First year included, inclusive."),
    end_year: int = Query(default=2100, description="Last year included, inclusive."),
    crime_type: str | None = Query(
        default=None,
        description=(
            "Scopes the heatmap and pattern insights only. The KPI and "
            "arrest-by-crime-type figures always cover every crime type in the "
            "year range, since both are comparisons across types."
        ),
    ),
    session: AsyncSession = Depends(get_async_db),
) -> AnalyticsResponse:
    """Everything the Analytics page needs, in one request.

    One endpoint rather than four: all four pieces come from the same small
    materialized view, so splitting them would mean four round trips
    re-deriving overlapping aggregates.

    The year bounds aren't validated against the data's actual range — an
    out-of-range year simply matches nothing and returns empty results, which
    keeps this from breaking as the dataset grows past any hardcoded bound.
    """
    return await analytics_service.get_analytics(session, start_year, end_year, crime_type)


Borough = Literal["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]


@router.get("/demographics", response_model=DemographicsResponse)
async def get_demographics(
    start_year: int = Query(default=2020, description="First year included, inclusive."),
    end_year: int = Query(default=2100, description="Last year included, inclusive."),
    crime_type: str | None = Query(default=None, description="A clean crime type name."),
    borough: Borough | None = Query(default=None),
    session: AsyncSession = Depends(get_async_db),
) -> DemographicsResponse:
    """Who is affected: complaints by victim and suspect age group, sex and race."""
    return await demographics_service.get_demographics(
        session, start_year, end_year, crime_type, borough
    )
