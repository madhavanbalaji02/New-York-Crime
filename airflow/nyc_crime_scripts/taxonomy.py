"""NYPD offense codes -> this project's crime types and categories.

NYPD complaints and arrests both carry KY_CD, a three-digit offense key, plus OFNS_DESC, its
description. The descriptions are truncated at 30 characters ("CRIMINAL MISCHIEF & RELATED OF"),
vary over the years for the same key, and several keys share one description (DANGEROUS DRUGS
is 117 for felonies and 235 for misdemeanors). So the clean type is chosen by KY_CD, never by
the description text.

Every key seen in either dataset from 2006 on is listed (checked against the Socrata API on
2026-12-10: 70 keys in complaints, 5 more in arrests only). An unknown future key maps to
"Other Offense" / "Other" instead of failing the load; `unmapped_keys()` lets the pipeline log it.

Categories mirror the Chicago project's seven so the dashboards and the chat assistant read the
same way: Property, Violent, Weapons, Drug, Sex offense, Public order, Other.
"""

from __future__ import annotations

from collections.abc import Iterable

PROPERTY, VIOLENT, WEAPONS, DRUG, SEX, PUBLIC_ORDER, OTHER = (
    "Property",
    "Violent",
    "Weapons",
    "Drug",
    "Sex offense",
    "Public order",
    "Other",
)
CATEGORIES = (PROPERTY, VIOLENT, WEAPONS, DRUG, SEX, PUBLIC_ORDER, OTHER)

UNKNOWN_TYPE = "Other Offense"

# KY_CD -> (clean crime type, category)
OFFENSE_TYPES: dict[int, tuple[str, str]] = {
    # ── violent ──────────────────────────────────────────────────────────────────────────
    101: ("Murder", VIOLENT),  # MURDER & NON-NEGL. MANSLAUGHTER (one record per victim)
    102: ("Negligent Homicide", VIOLENT),  # HOMICIDE-NEGLIGENT-VEHICLE
    103: ("Negligent Homicide", VIOLENT),  # HOMICIDE-NEGLIGENT,UNCLASSIFIE
    105: ("Robbery", VIOLENT),
    106: ("Felony Assault", VIOLENT),
    124: ("Kidnapping", VIOLENT),
    344: ("Misdemeanor Assault", VIOLENT),  # ASSAULT 3 & RELATED OFFENSES
    355: ("Offenses Against The Person", VIOLENT),
    # ── sex offenses ─────────────────────────────────────────────────────────────────────
    104: ("Rape", SEX),
    116: ("Sex Crimes", SEX),  # FELONY SEX CRIMES
    233: ("Sex Crimes", SEX),
    115: ("Prostitution", SEX),
    234: ("Prostitution", SEX),
    356: ("Prostitution", SEX),
    460: ("Prostitution", SEX),  # LOITERING/DEVIATE SEX
    # ── property ─────────────────────────────────────────────────────────────────────────
    107: ("Burglary", PROPERTY),
    109: ("Grand Larceny", PROPERTY),
    110: ("Motor Vehicle Theft", PROPERTY),  # GRAND LARCENY OF MOTOR VEHICLE
    342: ("Motor Vehicle Theft", PROPERTY),  # PETIT LARCENY OF MOTOR VEHICLE
    111: ("Possession Of Stolen Property", PROPERTY),
    232: ("Possession Of Stolen Property", PROPERTY),
    112: ("Theft Fraud", PROPERTY),  # THEFT-FRAUD
    113: ("Forgery", PROPERTY),
    114: ("Arson", PROPERTY),
    121: ("Criminal Mischief", PROPERTY),
    351: ("Criminal Mischief", PROPERTY),
    230: ("Jostling", PROPERTY),  # pickpocketing-type offenses
    231: ("Burglary", PROPERTY),  # BURGLAR'S TOOLS
    238: ("Fraud", PROPERTY),  # FRAUDULENT ACCOSTING
    340: ("Fraud", PROPERTY),  # FRAUDS
    358: ("Fraud", PROPERTY),  # OFFENSES INVOLVING FRAUD
    341: ("Petit Larceny", PROPERTY),
    343: ("Theft Of Services", PROPERTY),  # OTHER OFFENSES RELATED TO THEFT
    352: ("Criminal Trespass", PROPERTY),
    353: ("Unauthorized Use Of A Vehicle", PROPERTY),
    # ── weapons ──────────────────────────────────────────────────────────────────────────
    118: ("Dangerous Weapons", WEAPONS),
    236: ("Dangerous Weapons", WEAPONS),
    455: ("Dangerous Weapons", WEAPONS),  # UNLAWFUL POSS. WEAP. ON SCHOOL
    # ── drugs ────────────────────────────────────────────────────────────────────────────
    117: ("Dangerous Drugs", DRUG),  # felony
    235: ("Dangerous Drugs", DRUG),  # misdemeanor
    250: ("Cannabis", DRUG),
    360: ("Dangerous Drugs", DRUG),  # LOITERING FOR DRUG PURPOSES
    577: ("Dangerous Drugs", DRUG),  # UNDER THE INFLUENCE OF DRUGS
    # ── public order ─────────────────────────────────────────────────────────────────────
    122: ("Gambling", PUBLIC_ORDER),
    350: ("Gambling", PUBLIC_ORDER),
    571: ("Gambling", PUBLIC_ORDER),  # LOITERING/GAMBLING (CARDS, DIC
    237: ("Escape", PUBLIC_ORDER),
    346: ("Alcohol Law Violation", PUBLIC_ORDER),
    349: ("Public Order Offenses", PUBLIC_ORDER),  # DISRUPTION OF A RELIGIOUS SERV
    359: ("Offenses Against Public Administration", PUBLIC_ORDER),
    361: ("Public Order Offenses", PUBLIC_ORDER),  # OFF. AGNST PUB ORD SENSBLTY &
    363: ("Public Order Offenses", PUBLIC_ORDER),  # OFFENSES AGAINST PUBLIC SAFETY
    572: ("Disorderly Conduct", PUBLIC_ORDER),
    575: ("Loitering", PUBLIC_ORDER),  # LOITERING,BEGGING
    578: ("Harassment", PUBLIC_ORDER),  # HARRASSMENT 2 (a violation)
    672: ("Loitering", PUBLIC_ORDER),
    # ── other ────────────────────────────────────────────────────────────────────────────
    119: ("Impaired Driving", OTHER),  # INTOXICATED/IMPAIRED DRIVING (felony)
    347: ("Impaired Driving", OTHER),
    348: ("Vehicle And Traffic Laws", OTHER),
    880: ("Traffic Infraction", OTHER),  # MOVING INFRACTIONS (arrests only)
    881: ("Traffic Infraction", OTHER),
    882: ("Traffic Infraction", OTHER),  # PARKING OFFENSES (arrests only)
    120: ("Offenses Involving Children", OTHER),
    345: ("Offenses Involving Children", OTHER),
    123: ("Other Offense", OTHER),  # ABORTION
    125: ("Other State Laws", OTHER),
    364: ("Other State Laws", OTHER),
    677: ("Other State Laws", OTHER),
    126: ("Miscellaneous Penal Law", OTHER),
    678: ("Miscellaneous Penal Law", OTHER),
    354: ("Other Offense", OTHER),  # ANTICIPATORY OFFENSES
    357: ("Other Offense", OTHER),  # FORTUNE TELLING
    362: ("Other Offense", OTHER),  # OFFENSES AGAINST MARRIAGE UNCL
    365: ("Administrative Code", OTHER),
    675: ("Administrative Code", OTHER),
    685: ("Administrative Code", OTHER),
    366: ("Health Code", OTHER),
    676: ("Health Code", OTHER),
    995: ("For Other Authorities", OTHER),  # arrests only: warrants for other agencies
}

# The forecast's per-crime-type models cover these, the highest-volume types that are
# reported consistently across the city. Everything else still counts towards the rollups.
FORECAST_CRIME_TYPES = (
    "Petit Larceny",
    "Harassment",
    "Misdemeanor Assault",
    "Grand Larceny",
    "Criminal Mischief",
    "Felony Assault",
    "Dangerous Drugs",
    "Robbery",
    "Burglary",
    "Motor Vehicle Theft",
    "Public Order Offenses",
    "Dangerous Weapons",
)

# Rollup rows of the per-crime-type forecast (studio_area_snapshot.crime_type), with the
# category each one sums. total_count sums everything.
ROLLUPS = {
    "violent_count": VIOLENT,
    "property_count": PROPERTY,
    "drug_count": DRUG,
    "weapon_count": WEAPONS,
}

LAW_CATEGORIES = {
    # complaints spell the level out; arrests use one letter
    "FELONY": "Felony",
    "MISDEMEANOR": "Misdemeanor",
    "VIOLATION": "Violation",
    "F": "Felony",
    "M": "Misdemeanor",
    "V": "Violation",
    "I": "Infraction",
}

BOROUGHS = {
    "MANHATTAN": "Manhattan",
    "BRONX": "Bronx",
    "BROOKLYN": "Brooklyn",
    "QUEENS": "Queens",
    "STATEN ISLAND": "Staten Island",
    # arrests use one letter
    "M": "Manhattan",
    "B": "Bronx",
    "K": "Brooklyn",
    "Q": "Queens",
    "S": "Staten Island",
}

# Precincts are named by ordinal ("75th Precinct") except three Manhattan ones.
_SPECIAL_PRECINCTS = {14: "Midtown South Precinct", 18: "Midtown North Precinct",
                      22: "Central Park Precinct"}


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def precinct_name(precinct: int) -> str:
    return _SPECIAL_PRECINCTS.get(precinct, f"{_ordinal(precinct)} Precinct")


def precinct_borough(precinct: int) -> str | None:
    """NYPD numbers precincts by patrol borough: 1-34 Manhattan, 40-52 Bronx, 60-94 Brooklyn,
    100-116 Queens (116 opened in 2024), 120-123 Staten Island."""
    for low, high, borough in ((1, 34, "Manhattan"), (40, 52, "Bronx"), (60, 94, "Brooklyn"),
                               (100, 116, "Queens"), (120, 123, "Staten Island")):
        if low <= precinct <= high:
            return borough
    return None


def crime_type(ky_cd: int | None) -> tuple[str, str]:
    if ky_cd is None:
        return UNKNOWN_TYPE, OTHER
    return OFFENSE_TYPES.get(int(ky_cd), (UNKNOWN_TYPE, OTHER))


def unmapped_keys(keys: Iterable[int | None]) -> set[int]:
    return {int(k) for k in keys if k is not None and int(k) not in OFFENSE_TYPES}


def crime_type_rows() -> list[dict]:
    """The crime_types lookup table loaded into Postgres (and used by Spark as a broadcast join)."""
    return [
        {"ky_cd": k, "crime_type_clean": name, "crime_category": category}
        for k, (name, category) in sorted(OFFENSE_TYPES.items())
    ]


def clean_type_names() -> list[str]:
    return sorted({name for name, _ in OFFENSE_TYPES.values()})
