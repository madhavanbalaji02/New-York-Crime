from pydantic import BaseModel


class HeatmapCell(BaseModel):
    day_of_week: int  # 0=Sunday .. 6=Saturday (Postgres EXTRACT(DOW) numbering)
    hour: int  # 0-23
    count: int


class PatternInsights(BaseModel):
    """Headline numbers for the temporal heatmap, over the selected filters."""

    total_incidents: int
    peak_hour: int
    peak_hour_count: int
    peak_day: int
    peak_day_count: int
    peak_slot_day: int
    peak_slot_hour: int
    peak_slot_count: int


class CrimeTypeArrestRate(BaseModel):
    crime_type: str
    arrests_per_100: float  # arrests per 100 complaints; can exceed 100
    arrests: int
    complaints: int


class KpiSummary(BaseModel):
    arrests_per_100_complaints: float
    total_arrests: int
    total_complaints: int
    # None when no crime type in range clears MIN_VOLUME_FOR_RATE_RANKING.
    highest_arrest_type: CrimeTypeArrestRate | None
    lowest_arrest_type: CrimeTypeArrestRate | None


class ArrestByCrimeType(BaseModel):
    crime_type: str
    complaints: int
    arrests: int


class AnalyticsResponse(BaseModel):
    start_year: int
    end_year: int
    # The crime-type filter, which scopes `heatmap`/`pattern_insights` only — `kpis` and
    # `arrest_by_crime_type` are cross-type comparisons and always cover every type in the
    # year range. See analytics_service for why.
    crime_type: str | None
    crime_types: list[str]  # every type present in the range, for the filter dropdown
    heatmap: list[HeatmapCell]
    pattern_insights: PatternInsights
    kpis: KpiSummary
    arrest_by_crime_type: list[ArrestByCrimeType]  # top N by complaints


class Share(BaseModel):
    label: str
    count: int
    share: float  # percent of the role's complaints, 0-100


class RoleProfile(BaseModel):
    age_group: list[Share]
    sex: list[Share]
    race: list[Share]


class DemographicsResponse(BaseModel):
    start_year: int
    end_year: int
    crime_type: str | None
    borough: str | None
    complaints: int
    victim: RoleProfile
    suspect: RoleProfile
