"""The answer to a question about figures, written by code.

A model used to write it and two sets of checks looked for mistakes afterwards. Three reviews in a
row found wrong sentences made of permitted words around a right figure: a fall called a rise, a
rate per 100,000 called per 1,000, "in every borough" for a citywide figure. So no model writes
these sentences. Every word comes from this file, and every figure, name, period and direction from
the result rows and the compiler's own record of what the query covered. `check` then looks for a
number in the finished text that is not a quoted cell, a total, a date or part of a name.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from nyc_crime_rag import areas, evidence, scope
from nyc_crime_rag import claims as claim_rules
from nyc_crime_rag.compiler import UNRECORDED

LISTED = 12  # rows written out; the table beside the answer has all of them
DEFAULT_LIMIT = 10  # rows a ranking returns when the question names no number
_PLURAL = {"Robbery": "robberies", "Burglary": "burglaries", "Murder": "murders", "Rape": "rapes", "Felony Assault": "felony assaults",
           "Misdemeanor Assault": "misdemeanor assaults", "Grand Larceny": "grand larcenies", "Petit Larceny": "petit larcenies",
           "Motor Vehicle Theft": "motor vehicle thefts", "Property": "property crimes", "Violent": "violent crimes", "Weapons": "weapons offenses", "Drug": "drug offenses",
           "Sex offense": "sex offenses", "Public order": "public order offenses"}
_PLURAL_ES = {"Robbery": "robos (Robbery)", "Burglary": "allanamientos (Burglary)", "Murder": "asesinatos", "Rape": "violaciones", "Felony Assault": "agresiones graves (Felony Assault)",
              "Misdemeanor Assault": "agresiones menores (Misdemeanor Assault)", "Grand Larceny": "hurtos mayores (Grand Larceny)",
              "Petit Larceny": "hurtos menores (Petit Larceny)", "Motor Vehicle Theft": "robos de vehículos (Motor Vehicle Theft)"}
_LAW = {"en": {"Felony": "felonies", "Misdemeanor": "misdemeanors", "Violation": "violations"},
        "es": {"Felony": "delitos graves (Felony)", "Misdemeanor": "delitos menores (Misdemeanor)", "Violation": "infracciones (Violation)"}}
_MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
           "es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]}
_DAYS_ES = {"Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles", "Thursday": "jueves", "Friday": "viernes", "Saturday": "sábado", "Sunday": "domingo"}
_KINDS = {"en": {"borough": "boroughs", "precinct": "precincts", "neighborhood": "neighborhoods", "council_district": "council districts", "crime_type": "crime types",
                 "crime_category": "crime categories", "law_category": "law categories", "month": "months", "year": "years", "day_of_week": "days of the week", "hour": "hours of the day",
                 "age_group": "age groups", "sex": "sexes", "race": "groups", "station_complex": "subway stations", "area": "areas you asked about"},
          "es": {"borough": "boroughs", "precinct": "comisarías", "neighborhood": "barrios", "council_district": "distritos del concejo", "crime_type": "tipos de delito",
                 "crime_category": "categorías de delito", "law_category": "categorías legales", "month": "meses", "year": "años", "day_of_week": "días de la semana", "hour": "horas del día",
                 "age_group": "grupos de edad", "sex": "sexos", "race": "grupos", "station_complex": "estaciones del metro", "area": "zonas de la pregunta"}}
_PERIODS = ("year", "month", "day_of_week", "hour")
_AREA_PREFIX = re.compile(r"^(borough|precinct|neighborhood|council district) (?=\S)")
_POINT = re.compile(r"^(?P<label>.+) \(in (?:borough|precinct|neighborhood|council district) (?P<area>.+)\)$")
_PART = re.compile(r"^(?P<a>.+) \(part in (?P<b>.+)\)$")
_INSIDE = re.compile(r"^(?P<label>.+?) \(inside (?P<area>[^()]+)\)$")
_LOWER = re.compile(r"\b(?:fewer|less|lower|safer|menos|menor)\b", re.IGNORECASE)
_BORDER = re.compile(r"^the areas bordering (?P<x>.+?): ")


@dataclass
class Built:
    text: str
    claims: list[dict] = field(default_factory=list)
    chart: dict | None = None
    numbers: set[str] = field(default_factory=set)  # other than cells: totals, dates, the rows' own names


@dataclass
class _Ctx:
    ev: evidence.Evidence
    about: dict
    es: bool
    cells: list[tuple[int, str]] = field(default_factory=list)  # the result cells quoted, in order
    inside: str = ""  # every row is the part of an area inside this one: said once, not on each row

    def t(self, en: str, es: str) -> str:
        return es if self.es else en

    @property
    def lang(self) -> str:
        return "es" if self.es else "en"

    def n(self, i: int, col: str) -> str:
        """One result cell as text, remembered so the validator can bind it."""
        v = self.ev.rows[i].get(col)
        if (i, col) not in self.cells:
            self.cells.append((i, col))
        return evidence._fmt(abs(v) if "change" in col else v)


# ── words for what, where and when ───────────────────────────────────────────────────────


def _join(names: list[str], es: bool = False, word: str = "") -> str:
    word = word or ("y" if es else "and")
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {word} {names[-1]}"


def _day(d: dt.date, es: bool, year: bool = True) -> str:
    m = _MONTHS["es" if es else "en"][d.month - 1]
    return (f"{d.day} de {m}" + (f" de {d.year}" if year else "")) if es else f"{m} {d.day}" + (f", {d.year}" if year else "")


def when(period: str | None, es: bool = False, bare: bool = False) -> str:
    """"in 2024", "from January 1 to November 27, 2026"; `bare` leaves out the opening word."""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)", period or "")
    if not m:
        return period or ""
    a, z = (dt.date.fromisoformat(x) for x in m.groups())
    after = z + dt.timedelta(days=1)
    into, since, to = ("en ", "desde ", " hasta ") if es else ("in ", "from ", " to ")
    if bare:
        into = since = ""
    if a == z:
        return ("" if bare else "el " if es else "on ") + _day(a, es)
    if (a.month, a.day) == (after.month, after.day) == (1, 1):
        return f"{into}{a.year}" if a.year == z.year else f"{since}{a.year}{to if es else ' through '}{z.year}"
    if a.day == after.day == 1:
        first, last = (_MONTHS["es" if es else "en"][d.month - 1] for d in (a, z))
        of = " de " if es else " "
        if (a.year, a.month) == (z.year, z.month):
            return f"{into}{first}{of}{a.year}"
        return f"{since}{first}{of + str(a.year) if a.year != z.year else ''}{to if es else ' through '}{last}{of}{z.year}"
    return f"{since}{_day(a, es, a.year != z.year)}{to}{_day(z, es)}"


def _place(name: str, es: bool) -> str:
    name = _AREA_PREFIX.sub("", name)
    if not es and " except " in name:
        a, _, b = name.partition(" except ")
        return f"{_place(a, es)} except {_place(b, es)}"
    if m := _PART.match(name):  # the overlap of two areas: "the Bronx part of Council District 8"
        a, b = m["a"], m["b"]
        if es:
            return f"la parte de {_place(b, es)} en {_place(a, es)}"
        return f"the {a} part of {_place(b, es)}" if a in areas.BOROUGHS else f"the part of {_place(a, es)} in {_place(b, es)}"
    if not es and re.search(r", | and ", name):  # "the Bronx, Brooklyn and the 75th Precinct"
        return re.sub(r"(?:^|(?<=, )|(?<= and ))(?=Bronx(?:,| and |$)|[\w ]+ Precinct(?:,| and |$))", "the ", name)
    if es:
        return "el Bronx" if name == "Bronx" else name
    return f"the {name}" if name == "Bronx" or re.search(r"\bPrecinct(?: \(|$)", name) and " except " not in name else name


def _where(c: _Ctx) -> str:
    """Where the figure was counted, from the areas the query covered."""
    out = _where_in(c)
    return re.sub(r"^in (?=Staten Island$)", "on ", out)


def _where_in(c: _Ctx) -> str:
    names = c.ev.entities
    if c.about.get("with_city") or c.about.get("area_mode") == "each" and "area" in c.ev.columns:
        return c.t("in the areas you asked about", "en las zonas de la pregunta")
    if not names or names == [scope.WHOLE_CITY]:
        return c.t("in New York City", "en la ciudad de Nueva York")
    if m := _BORDER.match(names[0]):
        return c.t(f"in the areas bordering {_place(m['x'], False)}", f"en las zonas que limitan con {_place(m['x'], True)}")
    kind = next((d for d in areas.KINDS if d in c.ev.columns), None)
    if kind and len(names) > 2 and {_AREA_PREFIX.sub("", n) for n in names} == {str(r.get(kind)) for r in c.ev.rows}:
        words = _KINDS[c.lang][kind]  # each one has its own row
        return c.t(f"in the {len(names)} {words} you asked about", f"en las {len(names)} zonas ({words}) de la pregunta")
    if len(names) == 1 and (m := _POINT.match(names[0])):
        return c.t(f"in {_place(m['area'], False)}, the area that contains {m['label']}", f"en {_place(m['area'], True)}, la zona que contiene {m['label']}")
    return c.t("in ", "en ") + _join([_place(n, c.es) for n in names], c.es)


def _limits(c: _Ctx, skip: tuple[str, ...] = ()) -> dict:
    return {k: v for k, v in c.ev.limits.items() if v is not None and k not in skip}


def _people(c: _Ctx, limits: dict) -> str:
    """"women and girls, ages 25-44", or nothing."""
    out = []
    if limits.get("sex"):
        out.append({"Female": c.t("women and girls", "mujeres y niñas"), "Male": c.t("men and boys", "hombres y niños")}.get(limits["sex"], str(limits["sex"])))
    if limits.get("age_group"):
        age = str(limits["age_group"])
        out.append({"<18": c.t("under 18", "menores de 18 años"), "65+": c.t("ages 65 and over", "65 años o más")}.get(age) or c.t(f"ages {age}", f"{age} años"))
    return ", ".join(out)


def subject(c: _Ctx, skip: tuple[str, ...] = (), typed: bool = True) -> str:
    """What was counted, in the plural: "reported robberies", "robbery arrests of women and girls"."""
    ev, lim, es = c.ev, _limits(c, skip), c.es
    types = list(ev.crime_types) if typed and "crime_types" not in skip else []
    if "people_shot" in ev.columns:
        return c.t("people shot", "personas heridas o muertas por disparos")
    if "shooting_incidents" in ev.columns or any(x.endswith("shooting_incidents") for x in ev.columns):
        return c.t("shooting incidents", "tiroteos")
    if any(x.endswith("people_shot") for x in ev.columns):
        return c.t("people shot", "personas heridas o muertas por disparos")
    names, law = _PLURAL_ES if es else _PLURAL, lim.get("law_category")
    kind = {False: c.t("attempted ", ""), True: c.t("completed ", "")}.get(lim.get("completed"), "")
    after = {False: " (tentativas)", True: " (consumados)"}.get(lim.get("completed"), "") if es else ""
    if ev.dataset == "arrests":
        out = c.t("arrests", "arrestos")
        if types:
            out += c.t(" for ", " por ") + _join([t if es else t.lower() for t in types], es, c.t("or", "o"))
        elif law:
            out += c.t(" for ", " por ") + _LAW[c.lang].get(law, str(law))
    elif len(types) == 1:
        out = c.t("reported ", "") + kind + (names.get(types[0]) or c.t(f"{types[0]} complaints", f"denuncias de {types[0]}")) + after
        out += " denunciados" if es and types[0] in names else ""
    elif types:
        out = c.t("reported ", "") + kind + c.t("complaints of ", "denuncias de ") + _join([t if es else t.lower() for t in types], es, c.t("or", "o")) + after
    elif law:
        out = c.t("reported ", "") + kind + _LAW[c.lang].get(law, str(law)) + after
    else:
        out = c.t("reported ", "") + kind + c.t("complaints", "denuncias") + after + ("" if kind or after else c.t(" of all types", " de todo tipo") if typed else "")
    if law and types:
        out += c.t(f" recorded as {_LAW['en'].get(law, law)}", f" registradas como {_LAW['es'].get(law, law)}")
    who = _people(c, lim)
    if lim.get("role"):
        role = c.t(str(lim["role"]), {"victim": "víctima", "suspect": "sospechoso"}.get(str(lim["role"]), str(lim["role"])))
        out += c.t(f" with a recorded {role}", f" con {role} registrado" if role == "sospechoso" else f" con {role} registrada") + (f" ({who})" if who else "")
    elif who:
        out += c.t(f" ({who} only)", f" (solo {who})")
    if (ev.scope.get("filters") or {}).get("subway_premises") and "subway_premises" not in skip:
        out += c.t(" in the subway", " en el metro")
    return out


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _label(c: _Ctx, i: int, dims: list[str], article: bool = True) -> str:
    """The row's own name: "January 2024", "5 PM", "the 114th Precinct in 2023"."""
    row, out, es = c.ev.rows[i], [], c.es
    dims = [d for d in dims if row.get(d) is not None]
    for d in dims:
        v = row[d]
        if d == "month" and isinstance(v, int) and 1 <= v <= 12:
            out.append(_MONTHS[c.lang][v - 1] + (f" {'de ' if es else ''}{row['year']}" if "year" in dims else ""))
        elif d == "year":
            if "month" not in dims:
                out.append(str(v))
        elif d == "hour" and isinstance(v, int):
            out.append(f"las {v}:00" if es else f"{(v % 12) or 12} {'AM' if v < 12 else 'PM'}")
        elif d == "day_of_week":
            out.append(_DAYS_ES.get(str(v), str(v)) if es else str(v))
        elif d == "age_group":
            out.append({"<18": c.t("under 18", "menores de 18"), "65+": c.t("ages 65 and over", "65 años o más")}.get(str(v)) or c.t(f"ages {v}", f"{v} años"))
        elif d in ("borough", "precinct", "neighborhood", "council_district", "area"):
            name = m["label"] if c.inside and (m := _INSIDE.match(str(v))) else str(v)
            out.append(_place(name, es) if article else name)
        else:
            out.append(str(v))
    out = list(dict.fromkeys(out))  # a name is said once
    if article and not es and len(out) == 2 and dims[0] in (*areas.KINDS, "area") and dims[1] in _PERIODS:
        return f"{out[0]} {({'hour': 'at', 'day_of_week': 'on'}).get(dims[1], 'in')} {out[1]}"  # "Queens in August"
    return ", ".join(out)


def _stated(c: _Ctx, dims: list[str]) -> list[str]:
    """The row labels that say something new. A column that holds one value which the sentence
    already gives (its place, year, crime type or group), or that repeats the area, is left out."""
    ev, rows = c.ev, c.ev.rows
    names = {_AREA_PREFIX.sub("", e) for e in ev.entities} if len(ev.entities) == 1 else set()

    def said(d: str) -> bool:
        values = {str(r.get(d)) for r in rows}
        if d in areas.KINDS and "area" in dims and all(r.get(d) == r.get("area") for r in rows):
            return True
        if len(values) != 1 or len(rows) > 1 and len(dims) == 1:
            return False
        v = values.pop()
        if d == "year":
            return True  # the period says it
        if d in areas.KINDS:
            return v in names
        if d in ("crime_type", "crime_category"):
            return ev.crime_types == [v] or tuple(ev.crime_types) == (v,)
        return d in ("sex", "age_group", "law_category") and str(ev.limits.get(d)) == v
    return [d for d in dims if not said(d)]


# ── one figure ───────────────────────────────────────────────────────────────────────────


def _count(c: _Ctx, col: str) -> str:
    v, what, at = c.ev.rows[0].get(col), subject(c), f"{_where(c)} {when(c.ev.period, c.es)}".strip()
    if v is None:
        return c.t(f"There is no published figure for {what} {at}.", f"No hay una cifra publicada de {what} {at}.")
    if v == 1:
        return f"{_cap(what)} {at}: {c.n(0, col)}."
    return c.t("There were ", "Hubo ") + f"{c.n(0, col)} {what} {at}."


def _average(c: _Ctx, col: str) -> str:
    a = c.ev.average
    unit = {"month": c.t("month", "mes"), "year": c.t("year", "año")}.get(a["per"], a["per"])
    units = {"mes": "meses", "año": "años"}.get(unit, unit + "s")
    return c.t(f"There were {evidence._fmt(a['value'])} {subject(c)} per {unit} on average {_where(c)} {when(c.ev.period)}, over {a['over']} whole {units}.",
               f"Hubo {evidence._fmt(a['value'])} {subject(c)} por {unit} en promedio {_where(c)} {when(c.ev.period, True)}, en {a['over']} {units} completos.")


def _share_said(c: _Ctx, part: list[str]) -> str:
    """The part of a share, as what it says about the whole: "were in the subway"."""
    lim, out = c.ev.limits, []
    if "crime_types" in part:
        out.append(c.t("were for ", "eran de ") + _join([t if c.es else t.lower() for t in c.ev.crime_types], c.es, c.t("or", "o")))
    if "law_category" in part:
        out.append(c.t("were ", "eran ") + _LAW[c.lang].get(lim.get("law_category"), str(lim.get("law_category"))))
    if "completed" in part:
        out.append(c.t("were completed", "fueron consumados") if lim.get("completed") else c.t("were attempted", "fueron tentativas"))
    who = _people(c, {k: v for k, v in lim.items() if k in part})
    if who:
        role = lim.get("role")
        out.append(c.t(f"had a {role} in this group: {who}", f"tenían una persona de este grupo: {who}") if role else c.t(f"were of this group: {who}", f"eran de este grupo: {who}"))
    if "subway_premises" in part:
        out.append(c.t("were in the subway", "fueron en el metro"))
    if "areas" in part:
        out.append(c.t("were ", "fueron ") + _where(c))
    return _join(out, c.es)


def _share(c: _Ctx, whole: str, part: list[str]) -> str:
    row = c.ev.rows[0]
    at = (c.t("in New York City", "en la ciudad de Nueva York") if "areas" in part else _where(c)) + " " + when(c.ev.period, c.es)
    what = subject(c, tuple(part))
    if row.get("share_pct") is None:
        return c.t(f"There were {c.n(0, whole)} {what} {at}, so there is no share to give.", f"Hubo {c.n(0, whole)} {what} {at}, así que no hay un porcentaje que dar.")
    return c.t(f"Of the {c.n(0, whole)} {what} {at}, {c.n(0, 'matching')} ({c.n(0, 'share_pct')}%) {_share_said(c, part)}.",
               f"De {c.n(0, whole)} {what} {at}, {c.n(0, 'matching')} ({c.n(0, 'share_pct')}%) {_share_said(c, part)}.")


def _moved(c: _Ctx, i: int, a: str, z: str, pct: str, unit: str = "") -> str:
    """"rose from 32 in 2024 to 49 in 2025, up 53.1%": the direction is worked out here."""
    row = c.ev.rows[i]
    old, new = row.get(a), row.get(z)
    first, last = (x if re.fullmatch(r"(?:in|en) .+", x) else f"({x})" for x in (when(row.get("earlier_period"), c.es), when(row.get("later_period"), c.es)))
    if old is None or new is None:
        gone = first if old is None else last
        had = "" if new is None and old is None else c.t(f"; the figure {last if old is None else first} is ", f"; la cifra {last if old is None else first} es ") + c.n(i, z if old is None else a) + unit
        return c.t(f"can't be compared, because there is no figure {gone}", f"no se puede comparar, porque no hay cifra {gone}") + had
    if old == new:
        return c.t(f"stayed the same, at {c.n(i, z)}{unit} both {first} and {last}", f"se mantuvo igual, en {c.n(i, z)}{unit}, tanto {first} como {last}")
    up = new > old
    out = c.t("rose" if up else "fell", "subió" if up else "bajó") + c.t(" from ", " de ") + f"{c.n(i, a)}{unit} {first} " + c.t("to ", "a ") + f"{c.n(i, z)}{unit} {last}"
    if row.get(pct) is None:
        return out + c.t("; a percent change from 0 can't be worked out", "; no se puede calcular un porcentaje a partir de 0")
    if not row[pct]:
        return out + c.t(", a change that rounds to 0%", ", un cambio que se redondea al 0%")
    return out + c.t(", up " if up else ", down ", ", un aumento del " if up else ", una disminución del ") + f"{c.n(i, pct)}%"


def _change(c: _Ctx, v: str) -> str:
    return c.t(f"The number of {subject(c)} {_where(c)} ", f"El número de {subject(c)} {_where(c)} ") + _moved(c, 0, f"earlier_{v}", f"later_{v}", "percent_change") + "."


def _rate(c: _Ctx, i: int, n: str) -> str:
    r = c.n(i, "per_100k_residents") if c.ev.rows[i].get("per_100k_residents") is not None else None
    if r is None:
        return c.t("no rate", "sin tasa")
    return c.t(f"{r} per 100,000 residents ({c.n(i, n)} in total, population {c.n(i, 'population')})", f"{r} por cada 100.000 residentes ({c.n(i, n)} en total, población {c.n(i, 'population')})")


# ── several rows ─────────────────────────────────────────────────────────────────────────


def _tied(c: _Ctx, rows: list[int], col: str, best) -> list[int]:
    return [i for i in rows if c.ev.rows[i].get(col) == best]


def _names(c: _Ctx, ids: list[int], dims: list[str], kinds: str) -> str:
    return f"{len(ids)} {kinds}" if len(ids) > 4 else _join([_label(c, i, dims) for i in ids], c.es)


def _extreme(c: _Ctx, ids: list[int], dims: list[str], kinds: str, most: str, tail: str, col: str, unit: str) -> str:
    """"X had the most ..., with 89", or who was tied for it."""
    n = c.n(ids[0], col) + unit
    who = _cap(_names(c, ids, dims, kinds))
    if len(ids) == 1:
        return c.t(f"{who} had {most}{tail}, with {n}", f"{who}: {most}{tail}, con {n}")
    return c.t(f"{who} were tied for {most}{tail}, with {n} each", f"{who} empatan: {most}{tail}, con {n} cada uno")


def nth(message: str) -> int:
    """"Which precinct was third?" -> 3; 0 when no place in the order is asked for."""
    from nyc_crime_rag import limits
    return limits.place_asked(message)


def _whole_years(period: str | None) -> bool:
    return bool(re.fullmatch(r"\d{4}-01-01 to \d{4}-12-31", period or ""))


def _unrecorded(c: _Ctx, i: int, dims: list[str]) -> bool:
    return any(c.ev.rows[i].get(d) in UNRECORDED for d in dims)


def _named(c: _Ctx, ids: list[int], dims: list[str]) -> list[int]:
    """The rows that can be the highest or the lowest: "Not recorded" is no place, age or sex."""
    return [i for i in ids if not _unrecorded(c, i, dims)] or ids


def _breakdown(c: _Ctx, dims: list[str], col: str, message: str) -> list[str]:
    ev, about = c.ev, c.about
    ids = [i for i, r in enumerate(ev.rows) if isinstance(r.get(col), int | float)]
    if not ids:
        return [c.t(f"There are no published figures for {subject(c)} {_where(c)} {when(ev.period)}.", f"No hay cifras publicadas de {subject(c)} {_where(c)} {when(ev.period, True)}.")]
    if all(_unrecorded(c, i, dims) for i in ids) and dims[0] not in _PERIODS:
        unit = "%" if col == "share_pct" else ""
        return [c.t(f"The records do not hold this breakdown for any of the {subject(c)} {_where(c)} {when(ev.period)}.",
                    f"Los registros no tienen este desglose para {subject(c)} {_where(c)} {when(ev.period, True)}."), *_listed(c, ids, dims, lambda i: _cell(c, i, col, unit), False, True)]
    order, down = about.get("order_by"), about.get("sort") != "asc"
    cap = int(about.get("top_n") or DEFAULT_LIMIT)
    ranked = order == col
    limited = ev.truncated or (order is not None and (bool(about.get("top_n")) or about.get("metric") in ("ranking", "rate_per_100k", "per_million_riders")) and len(ev.rows) >= cap)
    kinds = _KINDS[c.lang].get(dims[0] if dims[0] != "year" or len(dims) == 1 else dims[-1], c.t("rows", "filas"))
    unit = {"per_100k_residents": c.t(" per 100,000 residents", " por cada 100.000 residentes"), "per_million_riders": c.t(" per million riders", " por millón de viajes"),
            "share_pct": "%", "arrests_per_100_complaints": c.t(" arrests per 100 complaints", " arrestos por cada 100 denuncias")}.get(col, "")
    typed = "crime_type" not in dims or bool(ev.crime_types)
    part = list(ev.share_part)
    what = subject(c, tuple(part), typed)
    thing = {"per_100k_residents": c.t(f"rate of {what}", f"tasa de {what}"), "per_million_riders": c.t(f"rate of {what}", f"tasa de {what}"),
             "arrests_per_100_complaints": c.t("ratio of arrests to complaints", "proporción de arrestos por denuncias")}.get(col)
    if col == "share_pct":
        thing = c.t(f"share of {what}", f"porcentaje de {what}") + (c.t(f" that {_share_said(c, part)}", f" que {_share_said(c, part)}") if part else "")
    most = c.t(f"the highest {thing}", f"la cifra más alta de {thing}") if thing else c.t(f"the most {what}", f"la mayor cantidad de {what}")
    least = c.t(f"the lowest {thing}", f"la cifra más baja de {thing}") if thing else c.t(f"the fewest {what}", f"la menor cantidad de {what}")
    at = f" {_where(c)} {when(ev.period, c.es)}".rstrip()
    lines = []
    values = [ev.rows[i][col] for i in ids]
    named = _named(c, ids, dims)
    best = [ev.rows[i][col] for i in named]
    top, low = _tied(c, named, col, max(best)), _tied(c, named, col, min(best))
    asked = nth(message)
    if c.about.get("with_city"):  # the city holds the other rows: no ranking between them
        return [c.t(f"{_cap(thing or what)} {when(ev.period)}:", f"{_cap(thing or what)} {when(ev.period, True)}:"), *_listed(c, ids, dims, lambda i: _cell(c, i, col, unit), False, True)]
    if len(ids) == 1 and ranked:
        end = _cell(c, ids[0], col, unit).partition(" (")[2]  # the count behind a rate
        return [_extreme(c, ids, dims, kinds, most if down else least, at, col, unit) + (f" ({end}" if end else "") + ".",
                c.t("Only the first in that order was asked for, so another with the same figure would not show.", "Solo se pidió el primero en ese orden, así que no se vería otro con la misma cifra.")]
    if len(ids) == 1:
        lines.append(f"{_cap(what if not thing else thing)}{at}, {_label(c, ids[0], dims)}: {_cell(c, ids[0], col, unit)}.")
        return lines
    if len(ids) == 2 and len(top) == 1 and dims == ["area"]:
        less = bool(_LOWER.search(message))  # the side that was asked about comes first
        a, z = (low[0], top[0]) if less else (top[0], low[0])
        return [c.t(f"{_cap(_label(c, a, dims))} had {('a lower ' if less else 'a higher ') + thing if thing else ('fewer ' if less else 'more ') + what} than {_label(c, z, dims)} {when(ev.period)}: {c.n(a, col)}{unit} against {c.n(z, col)}{unit}.",
                    f"{_cap(_label(c, a, dims))} tuvo {('una cifra más baja de ' if less else 'una cifra más alta de ') + thing if thing else ('menos ' if less else 'más ') + what} que {_label(c, z, dims)} {when(ev.period, True)}: {c.n(a, col)}{unit} frente a {c.n(z, col)}{unit}.")]
    summed = (ev.summary.get(col) or {}).get("total") if about.get("area_mode") == "together" and len(about.get("area_keys") or []) > 1 else None
    if summed is not None and not limited and not ev.average and len(ids) == len(ev.rows):  # one total was asked for: it comes first
        lines.append(c.t(f"There were {evidence._fmt(summed)} {what}{at} in all.", f"Hubo {evidence._fmt(summed)} {what}{at} en total."))
        return lines + _listed(c, ids, dims, lambda i: _cell(c, i, col, unit), False, True)
    if dims == ["year"] and len(ids) == 2 and not ranked and not thing and _whole_years(ev.period):
        a, z = ids  # two whole years side by side: which way it went, never their sum
        old, new = values
        if old == new:
            return [c.t(f"{_cap(what)} {_where(c)} stayed the same: {c.n(a, col)} in both {ev.rows[a]['year']} and {ev.rows[z]['year']}.",
                        f"{_cap(what)} {_where(c)}: la misma cifra, {c.n(a, col)}, en {ev.rows[a]['year']} y {ev.rows[z]['year']}.")]
        return [c.t(f"{_cap(what)} {_where(c)} {'rose' if new > old else 'fell'} from {c.n(a, col)} in {ev.rows[a]['year']} to {c.n(z, col)} in {ev.rows[z]['year']}.",
                    f"{_cap(what)} {_where(c)}: la cifra {'subió' if new > old else 'bajó'} de {c.n(a, col)} en {ev.rows[a]['year']} a {c.n(z, col)} en {ev.rows[z]['year']}.")]
    if len(named) == 1:
        lines.append(f"{_cap(what if not thing else thing)}{at}, {_label(c, named[0], dims)}: {_cell(c, named[0], col, unit)}.")
    elif len(top) == len(named):
        lines.append(c.t(f"The {len(named)} {kinds} listed had the same figure for {thing or what}{at}: {c.n(ids[0], col)}{unit} each.",
                         f"Las {len(named)} filas ({kinds}) tienen la misma cifra de {thing or what}{at}: {c.n(ids[0], col)}{unit} cada una."))
    elif limited and ranked:
        lines.append(_extreme(c, top if down else low, dims, kinds, most if down else least, at, col, unit) + ".")
    elif limited:
        lines.append(_extreme(c, top, dims, kinds, most, at + c.t(" among the rows listed", " entre las filas mostradas"), col, unit) + ".")
    else:
        lines.append(_extreme(c, top, dims, kinds, most, at, col, unit) + ". " + _extreme(c, low, dims, kinds, c.t("the lowest" if thing else "the fewest", "la cifra más baja" if thing else "la menor cantidad"), "", col, unit) + ".")
    if limited and ranked and len(top) == len(named):
        lines.append(c.t(f"Other {kinds} not listed may have the same figure.", "Puede haber otras filas con la misma cifra que no aparecen."))
    if asked and ranked and len(named) >= asked:
        i = named[asked - 1]
        same = [j for j in named if j != i and ev.rows[j][col] == ev.rows[i][col]]
        lines.append(c.t(f"Number {asked} in that order is {_label(c, i, dims)}, with {c.n(i, col)}{unit}" + (f", tied with {_names(c, same, dims, kinds)}" if same else ""),
                         f"El número {asked} en ese orden es {_label(c, i, dims)}, con {c.n(i, col)}{unit}" + (f", empatado con {_names(c, same, dims, kinds)}" if same else "")) + ".")
    if len(dims) == 1 and len(named) < len(ids) < 3 and not ranked:  # too short for a list: said here
        lines += [f"{_cap(_label(c, i, dims))}: {_cell(c, i, col, unit)}." for i in ids if i not in named]
    total = (ev.summary.get(col) or {}).get("total")
    one_kind = len(ids) > 2 and dims == ["area"] and len({k for k, _ in about.get("area_keys") or []}) == 1  # they can't overlap
    if total is not None and not limited and len(ids) == len(ev.rows) and ("area" not in dims or one_kind) and not ev.average and not about.get("neighbors_of"):
        lines.append(c.t(f"The {len(ids)} rows add up to {evidence._fmt(total)}.", f"Las {len(ids)} filas suman {evidence._fmt(total)}."))
    lines += _listed(c, ids, dims, lambda i: _cell(c, i, col, unit), ranked)
    return lines


def _cell(c: _Ctx, i: int, col: str, unit: str) -> str:
    row = c.ev.rows[i]
    if col == "per_100k_residents":
        return _rate(c, i, next(x for x in c.ev.columns if x in ("complaints", "arrests", "shooting_incidents", "people_shot")))
    if col == "per_million_riders":
        return f"{c.n(i, col)}{unit} (" + c.t(f"{c.n(i, 'complaints')} complaints, {c.n(i, 'ridership')} riders)", f"{c.n(i, 'complaints')} denuncias, {c.n(i, 'ridership')} viajes)")
    if col == "arrests_per_100_complaints":
        return f"{c.n(i, col)}{unit} ({c.n(i, 'arrests')} " + c.t("arrests", "arrestos") + f", {c.n(i, 'complaints')} " + c.t("complaints)", "denuncias)")
    if col == "share_pct":
        whole = next((x for x in c.ev.columns if x.startswith("all_")), None)
        count = f"{c.n(i, 'matching')} " + c.t("of", "de") + f" {c.n(i, whole)}" if whole else c.n(i, next(x for x in c.ev.columns if x in ("complaints", "arrests", "shooting_incidents", "people_shot")))
        return f"{c.n(i, col)}% ({count})"
    return c.n(i, col) + unit if row.get(col) is not None else c.t("no published figure", "sin cifra publicada")


def _listed(c: _Ctx, ids: list[int], dims: list[str], say, ranked: bool, always: bool = False) -> list[str]:
    """The rows in words, as many as fit; the claims of the validator cap how many that is."""
    if len(ids) > LISTED and not ranked:
        return [c.t(f"The table has all {len(c.ev.rows):,} rows.", f"La tabla tiene las {len(c.ev.rows):,} filas.")]
    if len(ids) < 3 and not ranked and not always and len(dims) == 1 and c.about.get("comparison") in (None, "none"):
        return []  # both are in the sentence already
    out, room = [], claim_rules.MAX_CLAIMS
    for k, i in enumerate(ids[:LISTED if len(ids) <= LISTED else DEFAULT_LIMIT]):
        mark = len(c.cells)
        line = f"{k + 1}. " if ranked and not _unrecorded(c, i, dims) else "- "
        line += f"{_cap(_label(c, i, dims, False))}: {say(i)}"
        if len(c.cells) > room:
            del c.cells[mark:]
            break
        out.append(line)
    if len(out) < len(ids):
        out.append(c.t(f"The table has all {len(c.ev.rows):,} rows.", f"La tabla tiene las {len(c.ev.rows):,} filas."))
    return ["", *out]


def _changes(c: _Ctx, dims: list[str], v: str, message: str) -> list[str]:
    ev, ids, diff = c.ev, list(range(len(c.ev.rows))), f"{v}_change"
    first, last = when(ev.rows[0].get("earlier_period"), c.es, True), when(ev.rows[0].get("later_period"), c.es, True)
    order, down = c.about.get("order_by"), c.about.get("sort") != "asc"
    limited = ev.truncated or len(ids) >= int(c.about.get("top_n") or DEFAULT_LIMIT)
    by = "percent_change" if order == "percent_change" else diff
    known = _named(c, [i for i in ids if isinstance(ev.rows[i].get(by), int | float)], dims)
    kinds = _KINDS[c.lang].get(dims[0], c.t("rows", "filas"))
    what = subject(c, typed="crime_type" not in dims or bool(ev.crime_types))
    lines = [c.t(f"Change in {what} {_where(c)}, {first} to {last}:", f"Cambio en {what} {_where(c)}, de {first} a {last}:")]

    if diff not in ev.columns:  # places named in the question, each compared with itself
        return lines + _listed(c, ids, dims, lambda i: _moved(c, i, f"earlier_{v}", f"later_{v}", "percent_change"), False, True)

    def extreme(sign: int) -> str:
        values = [sign * ev.rows[i][by] for i in known]
        if not values or max(values) <= 0:
            return c.t(f"none of the {kinds} listed " + ("rose" if sign > 0 else "fell"), f"ninguna de las filas mostradas ({kinds}) " + ("subió" if sign > 0 else "bajó"))
        tied = [i for i in known if sign * ev.rows[i][by] == max(values)]
        amount = c.t("up " if sign > 0 else "down ", "sube " if sign > 0 else "baja ") + c.n(tied[0], by) + ("%" if by == "percent_change" else "")
        size = c.t("the largest " + ("increase" if sign > 0 else "decrease"), "el mayor " + ("aumento" if sign > 0 else "descenso"))
        return c.t(f"{size} was in " if dims[0] not in ("crime_type", "crime_category", "law_category") else f"{size} was for ", f"{size}: ") + f"{_names(c, tied, dims, kinds)} ({amount})"

    if by == order and limited:
        lines.append(_cap(extreme(1 if down else -1)) + ".")
    else:
        lines.append(_cap(extreme(1)) + "; " + extreme(-1) + ".")
    asked = nth(message)
    if asked and by == order and len(ids) >= asked:
        lines.append(c.t(f"Number {asked} in that order is {_label(c, ids[asked - 1], dims)}.", f"El número {asked} en ese orden es {_label(c, ids[asked - 1], dims)}."))

    def say(i: int) -> str:
        row = ev.rows[i]
        a, z, d = row[f"earlier_{v}"], row[f"later_{v}"], row[diff]
        out = f"{c.n(i, f'earlier_{v}')} {c.t('to', 'a')} {c.n(i, f'later_{v}')}"
        if a == z:
            return out + c.t(", no change", ", sin cambio")
        out += (c.t(", up ", ", sube ") if d > 0 else c.t(", down ", ", baja ")) + c.n(i, diff)
        return out + (f" ({c.n(i, 'percent_change')}%)" if row.get("percent_change") is not None else "")
    return lines + _listed(c, ids, dims, say, by == order)


def _rate_changes(c: _Ctx, dims: list[str]) -> list[str]:
    unit = c.t(" per 100,000 residents", " por cada 100.000 residentes")
    cols = ("earlier_per_100k_residents", "later_per_100k_residents", "rate_percent_change")
    if not dims:
        return [c.t(f"The rate of {subject(c)} {_where(c)} ", f"La tasa de {subject(c)} {_where(c)} ") + _moved(c, 0, *cols, unit) + "."]
    order, down = c.about.get("order_by"), c.about.get("sort") != "asc"
    ids = [i for i, r in enumerate(c.ev.rows) if isinstance(r.get(order), int | float)]
    lines = [c.t(f"Rates of {subject(c)} {_where(c)}, per 100,000 residents.", f"Tasas de {subject(c)} {_where(c)}, por cada 100.000 residentes.")]
    if ids:
        side = when(c.ev.rows[ids[0]].get(str(order).split("_")[0] + "_period"), c.es)
        tied = _tied(c, ids, order, c.ev.rows[ids[0]][order])
        lines.append(_extreme(c, tied, dims, _KINDS[c.lang].get(dims[0], ""), c.t("the highest rate" if down else "the lowest rate", "la tasa más alta" if down else "la tasa más baja"), f" {side}", order, unit) + ".")
    return lines + _listed(c, list(range(len(c.ev.rows))), dims, lambda i: _moved(c, i, *cols), bool(ids))


def _compstat(c: _Ctx) -> list[str]:
    out = []
    for i, r in enumerate(c.ev.rows[:6]):
        end = dt.date.fromisoformat(str(r["week_end"])[:10])
        where = c.t("citywide", "en toda la ciudad") if str(r["area_name"]).lower() == "citywide" else c.t("in ", "en ") + _place(str(r["area_name"]), c.es)
        out.append(c.t(f"In the week ending {_day(end, False)}, NYPD CompStat counted {c.n(i, 'week')} complaints for {r['category']} {where}, against {c.n(i, 'week_prev')} in the same week a year earlier. "
                       f"The latest 28 days had {c.n(i, 'd28')}, against {c.n(i, 'd28_prev')} a year earlier, and the year to date {c.n(i, 'ytd')}, against {c.n(i, 'ytd_prev')}.",
                       f"En la semana que terminó el {_day(end, True)}, CompStat contó {c.n(i, 'week')} denuncias de {r['category']} {where}, frente a {c.n(i, 'week_prev')} en la misma semana del año anterior. "
                       f"Los últimos 28 días tuvieron {c.n(i, 'd28')}, frente a {c.n(i, 'd28_prev')} un año antes, y el año hasta la fecha {c.n(i, 'ytd')}, frente a {c.n(i, 'ytd_prev')}."))
    return out


# ── the whole answer ─────────────────────────────────────────────────────────────────────


def compose(ev: evidence.Evidence, about: dict, notes: list[str], message: str, es: bool = False) -> Built | None:
    """The answer in words for a compiled result; None for a result this module has no sentence for
    (then the plain list of rows is shown, never a model's text)."""
    c = _Ctx(ev, about, es)
    cols = set(ev.columns)
    metrics = evidence._metric_cols(ev)
    dims = [x for x in ev.columns if x not in metrics and x not in ("earlier_period", "later_period")]
    if not ev.rows:
        head = c.t(f"No records matched this question: {subject(c)} {_where(c)} {when(ev.period)}.", f"Ningún registro coincide con esta pregunta: {subject(c)} {_where(c)} {when(ev.period, True)}.")
        return Built("\n\n".join([head, *_notes(c, notes)]), numbers=_numbers(c, [], notes))
    dims = _stated(c, dims)
    parts = {m and m["area"] for r in ev.rows for d in dims if d in areas.KINDS for m in [_INSIDE.match(str(r.get(d)))]}
    c.inside = next(iter(parts)) or "" if len(parts) == 1 and len(ev.rows) > 1 else ""
    v = next((x.removeprefix("earlier_") for x in ev.columns if x.startswith("earlier_") and x not in ("earlier_period", "earlier_per_100k_residents")), "")
    main = next((x for x in ("per_100k_residents", "per_million_riders", "arrests_per_100_complaints", "share_pct") if x in cols), None)
    if {"week", "d28", "ytd"} <= cols:
        lines = _compstat(c)
    elif "rate_percent_change" in cols:
        lines = _rate_changes(c, dims)
    elif v:
        lines = _changes(c, dims, v, message) if dims else [_change(c, v)]
    elif ev.average and len(metrics) == 1:
        lines = [_average(c, metrics[0])] + _listed(c, list(range(len(ev.rows))), dims, lambda i: c.n(i, metrics[0]), False)
    elif dims and (main or len(metrics) == 1):
        lines = _breakdown(c, dims, main or metrics[0], message)
    elif len(ev.rows) != 1:
        return None
    elif main == "share_pct":
        lines = [_share(c, next(x for x in ev.columns if x.startswith("all_")), list(ev.share_part))]
    elif main == "per_100k_residents":
        lines = [c.t(f"The rate of {subject(c)} {_where(c)} {when(ev.period)} was ", f"La tasa de {subject(c)} {_where(c)} {when(ev.period, True)} fue de ")
                 + _rate(c, 0, next(x for x in metrics if x not in ("population", main))) + "."]
    elif main == "per_million_riders":
        lines = [c.t(f"There were {c.n(0, main)} {subject(c)} per million riders {_where(c)} {when(ev.period)} ({c.n(0, 'complaints')} complaints, {c.n(0, 'ridership')} riders).",
                     f"Hubo {c.n(0, main)} {subject(c)} por millón de viajes {_where(c)} {when(ev.period, True)} ({c.n(0, 'complaints')} denuncias, {c.n(0, 'ridership')} viajes).")]
    elif main:
        if ev.rows[0].get(main) is None:
            return None
        lines = [c.t(f"There were {c.n(0, main)} arrests per 100 complaints {_where(c)} {when(ev.period)}", f"Hubo {c.n(0, main)} arrestos por cada 100 denuncias {_where(c)} {when(ev.period, True)}")
                 + (c.t(" for ", " por ") + _join([t if es else t.lower() for t in ev.crime_types], es, c.t("or", "o")) if ev.crime_types else "")
                 + c.t(f": {c.n(0, 'arrests')} arrests and {c.n(0, 'complaints')} complaints.", f": {c.n(0, 'arrests')} arrestos y {c.n(0, 'complaints')} denuncias.")]
    elif len(metrics) == 1:
        lines = [_count(c, metrics[0])]
    else:
        return None
    if c.inside and not about.get("cut_keys"):
        lines.append(c.t(f"Each row counts only the part inside {_place(c.inside, es)}.", f"Cada fila cuenta solo la parte dentro de {_place(c.inside, es)}."))
    if len(ev.crime_types) > 1 and "crime_type" not in dims and "category" not in cols and "crime_types" not in ev.share_part:
        lines.append(c.t("The crime types named are counted together.", "Los tipos de delito nombrados se cuentan juntos."))
    if ev.truncated:
        lines.append(c.t("The result was capped, so the table is not the complete result.", "El resultado se recortó, así que la tabla no está completa."))
    text = "\n".join(lines)
    extra = _notes(c, notes)
    if extra:
        text += "\n\n" + "\n".join(extra)
    return Built(text, [evidence.cell_claim(ev, i, x) for i, x in c.cells], _chart(c, dims, main or (metrics[0] if len(metrics) == 1 else f"{v}_change" if v and dims else None)),
                 _numbers(c, dims, notes))


def _notes(c: _Ctx, notes: list[str]) -> list[str]:
    seen = [n for n in dict.fromkeys(notes) if n and not n.startswith("Part: ")]
    return [c.t("Note: ", "Nota (en inglés): ") + n for n in seen]


_NUMBER = re.compile(r"\d[\d,.]*\d|\d")


def _numbers(c: _Ctx, dims: list[str], notes: list[str]) -> set[str]:
    """Every number the text may hold besides the quoted cells, and why: names, dates, notes, totals."""
    ev = c.ev
    row_names = [_label(c, i, dims) for i in range(len(ev.rows))] + [str(r.get(k)) for r in ev.rows[:1] for k in ("week_end", "area_name")]
    periods = [when(p, c.es) for p in (ev.period, *(r.get(f"{s}_period") for r in ev.rows[:1] for s in claim_rules.SIDES)) if p]
    if any(r.get("week_end") for r in ev.rows[:1]):
        periods.append(_day(dt.date.fromisoformat(str(ev.rows[0]["week_end"])[:10]), c.es) + " 28")
    totals = [evidence._fmt(s["total"]) for s in ev.summary.values() if isinstance(s, dict) and "total" in s]
    average = [evidence._fmt(ev.average["value"]), str(ev.average["over"])] if ev.average else []
    words = [_where(c), _people(c, _limits(c)), *notes, *row_names, *periods, *totals, *average, "100,000 100.000 100 0", f"{len(ev.rows):,} {len(ev.rows)}"]
    ties = [str(n) for n in range(5, len(ev.rows) + 1)]  # "12 precincts were tied"
    return {n for w in words for n in _NUMBER.findall(w)} | set(ties)


def check(built: Built, ev: evidence.Evidence) -> list[str]:
    """What is wrong with a finished text: a claim its cell does not hold, or a number from nowhere."""
    table = claim_rules.Table.from_evidence(ev)
    _, problems = claim_rules.check_claims(table, built.claims)
    cells = {n for x in built.claims for v in [x["value"]] if isinstance(v, int | float) for n in _NUMBER.findall(evidence._fmt(abs(v)))}
    ranks = {m[1] for m in re.finditer(r"(?m)^(\d+)\. ", built.text)} | {m[1] for m in re.finditer(r"(?:Number|El número) (\d+) (?:in|en) ", built.text)}
    stray = [n for n in _NUMBER.findall(built.text) if n not in cells | built.numbers | ranks]
    return list(problems) + ([f"numbers not taken from the result: {', '.join(stray[:5])}"] if stray else [])


def _chart(c: _Ctx, dims: list[str], col: str | None) -> dict | None:
    """The chart that goes with the rows, chosen by their shape."""
    if not col or col not in c.ev.columns or not 1 <= len(dims) <= 2 or len(c.ev.rows) < 3:
        return None
    x = next((d for d in dims if d in _PERIODS), dims[0])
    color = next((d for d in dims if d != x), None)
    if set(dims) == {"year", "month"}:
        x, color = "month", "year"
    what = subject(c, tuple(c.ev.share_part), "crime_type" not in dims or bool(c.ev.crime_types))
    label = {"per_100k_residents": c.t(" per 100,000 residents", " por cada 100.000 residentes"), "per_million_riders": c.t(" per million riders", " por millón de viajes"),
             "share_pct": c.t(", percent", ", porcentaje"), "arrests_per_100_complaints": c.t(", arrests per 100 complaints", ", arrestos por cada 100 denuncias")}.get(col, "")
    return {"mark": "line" if x in ("year", "month", "hour") and len({r.get(x) for r in c.ev.rows}) > 2 else "bar", "x": x, "y": col, "color": color, "title": _cap(what) + label}
