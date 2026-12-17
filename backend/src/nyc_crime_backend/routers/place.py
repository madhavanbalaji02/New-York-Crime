from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.place import PlaceCandidate, PlaceProfile
from nyc_crime_backend.services import place_service

router = APIRouter(prefix="/api/place", tags=["place"])


@router.get("/search", response_model=list[PlaceCandidate])
async def search(q: str = Query(min_length=3, max_length=200)) -> list[PlaceCandidate]:
    """NYC address suggestions from the city's GeoSearch geocoder."""
    try:
        return await place_service.search(q)
    except place_service.GeocoderUnavailable as exc:
        raise HTTPException(502, "The city's address search is unavailable; try again.") from exc


@router.get("/profile", response_model=PlaceProfile)
async def profile(
    lat: float = Query(ge=-90, le=90),
    lon: float = Query(ge=-180, le=180),
    session: AsyncSession = Depends(get_async_db),
) -> PlaceProfile:
    """Reported-crime profile of the neighborhood around a point."""
    if not place_service.in_nyc(lat, lon):
        raise HTTPException(422, "That point is outside New York City.")
    return await place_service.get_profile(session, lat, lon)
