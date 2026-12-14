"""Read-only references to tables owned by the data pipeline (airflow/nyc_crime_scripts/
load/load_postgres.py): crime_incidents, arrests, the area name lookups and the two
analytics materialized views.

Deliberately built on a standalone MetaData(), NOT db.models.Base.metadata.
alembic/env.py sets target_metadata = Base.metadata for autogenerate — if these tables
shared that metadata, they'd only be partially mapped here (just the columns this API
needs), and `alembic revision --autogenerate` would see "columns in the DB that aren't in
the model" and could propose dropping them. Keeping this on its own MetaData makes that
impossible: Alembic never sees these tables at all. The API only ever SELECTs from them.
"""

from sqlalchemy import TIMESTAMP, Column, Integer, MetaData, Table, Text

existing_metadata = MetaData()

crime_incidents = Table(
    "crime_incidents",
    existing_metadata,
    Column("CMPLNT_NUM", Text),
    Column("INCIDENT_DATE", TIMESTAMP),
    Column("CRIME_TYPE_CLEAN", Text),
    Column("PRECINCT", Integer),
    Column("COUNCIL_DISTRICT", Integer),
    Column("NTA_CODE", Text),
    Column("YEAR", Integer),
)

# Aggregate cube over crime_incidents (year x crime_type x day_of_week x hour -> count),
# a few hundred thousand rows instead of ~10M. A materialized view rebuilt by the pipeline
# on every load. The Analytics page changes its filters interactively; against the cube
# each change costs milliseconds instead of a scan of every complaint.
temporal_crime_stats = Table(
    "temporal_crime_stats",
    existing_metadata,
    Column("year", Integer),
    Column("crime_type", Text),
    Column("day_of_week", Integer),  # Postgres EXTRACT(DOW): 0=Sunday .. 6=Saturday
    Column("hour", Integer),  # 0-23
    Column("incident_count", Integer),
)

# Arrests per year and crime type (from the separate NYPD arrests dataset): NYPD complaint
# records carry no arrest flag, so arrest figures are compared with complaint counts.
arrest_stats = Table(
    "arrest_stats",
    existing_metadata,
    Column("year", Integer),
    Column("crime_type", Text),
    Column("arrests", Integer),
)

# Complaints by victim and suspect age group / sex / race, per year, crime type and precinct.
# Written by the pipeline (airflow/nyc_crime_scripts/demographics.py) from Socrata's
# server-side aggregates; about 2M rows.
complaint_demographics = Table(
    "complaint_demographics",
    existing_metadata,
    Column("year", Integer),
    Column("crime_type_clean", Text),
    Column("crime_category", Text),
    Column("precinct", Integer),
    Column("borough", Text),
    Column("role", Text),  # victim | suspect
    Column("age_group", Text),
    Column("sex", Text),
    Column("race", Text),
    Column("complaints", Integer),
)

precinct_names = Table(
    "precinct_names",
    existing_metadata,
    Column("precinct_id", Integer),
    Column("precinct_name", Text),
    Column("borough", Text),
)

council_district_names = Table(
    "council_district_names",
    existing_metadata,
    Column("council_district_id", Integer),
    Column("council_district_name", Text),
    Column("borough", Text),
)

neighborhood_names = Table(
    "neighborhood_names",
    existing_metadata,
    Column("nta_code", Text),
    Column("nta_name", Text),
    Column("borough", Text),
    Column("nta_type", Text),
)
