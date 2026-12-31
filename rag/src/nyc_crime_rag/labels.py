"""Names that may be shown to a visitor.

A place or crime name reaches a reply, a heading, an event or an error only from a list this service
publishes: the boroughs, the official neighborhoods and their everyday names, numbered precincts and
council districts, the recorded crime types. A name the planner wrote is never repeated, and neither
is one the visitor typed: a question can carry instructions, a secret or a person's name as easily as
a planner can. What cannot be named from a list is called "that place".

The one name from outside is a building's, as the city's own address service writes it (`landmark`).
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

import yaml

from nyc_crime_rag.semantic import CATEGORIES

_KNOWLEDGE = Path(__file__).parent / "knowledge"
BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")
_NAMED_PRECINCTS = ("Midtown South Precinct", "Midtown North Precinct", "Central Park Precinct")
_NUMBERED = re.compile(r"(?:\d{1,3}(?:st|nd|rd|th) Precinct|Precinct \d{1,3}|(?:City )?Council District \d{1,2})")
# A building or an address as the address service writes it: a few plain words, no sentence.
_LANDMARK = re.compile(r"[^\W_][\w .'’&/()#-]{1,79}")
_MOST_WORDS = 10


def _key(name: str) -> str:
    return re.sub(r"[^\w]+", " ", str(name or "").lower()).strip()


@lru_cache
def _official() -> frozenset[str]:
    with open(_KNOWLEDGE / "nta_names.csv", newline="") as f:
        return frozenset({r["name"] for r in csv.DictReader(f)} | {*BOROUGHS, *_NAMED_PRECINCTS})


@lru_cache
def _listed() -> dict[str, str]:
    """Every name on our lists, by its key, spelled as the list spells it."""
    from nyc_crime_rag.resolve import BOROUGH_ALIASES
    aliases = yaml.safe_load((_KNOWLEDGE / "aliases.yaml").read_text())
    return {_key(n): n for n in (*BOROUGH_ALIASES, *map(str, aliases), *_official())}


def official(name) -> str | None:
    """The name, if it is exactly the published name of an area; else None."""
    ok = isinstance(name, str) and (name in _official() or _NUMBERED.fullmatch(name))
    return name if ok else None


def known(name) -> str | None:
    """Our own spelling of a name on our lists ("wall street" -> "Wall Street"); else None."""
    return official(name) or _listed().get(_key(name))


def landmark(name) -> str | None:
    """A building or address from the address service, if it reads like one."""
    text = re.sub(r"\s+", " ", str(name or "")).strip()
    return text if _LANDMARK.fullmatch(text) and len(text.split()) <= _MOST_WORDS else None


def area(place: dict | None) -> str | None:
    """The published name of the area a place resolved to."""
    return official(((place or {}).get("primary") or {}).get("name"))


def shown(place: dict | None) -> str | None:
    """What to call a resolved place: the building by its official label, an area by its name."""
    return landmark(((place or {}).get("point") or {}).get("label")) or area(place)


def crime_type(name) -> str | None:
    """A recorded crime type or category, spelled as recorded; else None."""
    from nyc_crime_rag.resolve import CRIME_TYPES
    return next((t for t in (*CRIME_TYPES, *CATEGORIES) if t == name), None)


def not_found(found: list[dict], missing: int) -> str:
    """Asked about places the data does not have: which were found, never what was not."""
    names = list(dict.fromkeys(n for p in found if (n := shown(p))))
    if names:
        had = names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" and {names[-1]}"
        head = f"I found {had}, but not the other {'place' if missing == 1 else 'places'} you named,"
    else:
        head = f"I couldn't find {'that place' if missing == 1 else 'those places'}"
    return (f"{head} among New York City's neighborhoods, precincts, council districts or boroughs. "
            "Could you give a neighborhood name, a precinct number or a street address?")
