from pydantic import BaseModel


class PlaceCandidate(BaseModel):
    label: str
    lat: float
    lon: float
    borough: str | None


class AreaRef(BaseModel):
    id: str
    name: str
    population: int | None = None


class ScopeRate(BaseModel):
    scope: str  # the neighborhood's name, its borough, or "New York City"
    complaints: int
    population: int | None
    per_100k: float | None


class TypeChange(BaseModel):
    crime_type: str
    complaints: int
    previous: int  # the 12 months before
    change_pct: float | None


class MonthCount(BaseModel):
    month: str  # YYYY-MM
    complaints: int


class DayForecast(BaseModel):
    date: str
    predicted: float


class NearestStation(BaseModel):
    name: str
    distance_m: int
    year: int
    complaints: int
    per_million_riders: float | None


class PlaceProfile(BaseModel):
    lat: float
    lon: float
    borough: str | None
    neighborhood: AreaRef | None
    precinct: AreaRef | None
    council_district: AreaRef | None
    window_start: str  # the 12 months compared: (window_start, data_through]
    data_through: str
    rates: list[ScopeRate]  # neighborhood, borough, city
    top_types: list[TypeChange]
    monthly: list[MonthCount]  # the neighborhood's last 24 months
    forecast: list[DayForecast]  # the neighborhood's next days
    shootings_12m: int | None
    nearest_station: NearestStation | None
