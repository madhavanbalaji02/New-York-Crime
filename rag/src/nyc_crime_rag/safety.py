"""Personal-safety questions and historical hourly patterns of reported complaints.

Reported complaints cannot say when a place is safe or how likely anyone is to become a
victim, and there is no hour-level forecast. So a personal-safety question ("safe time to visit
One World Trade Center tomorrow", "¿cuál es la hora más segura para visitar ...?") gets a fixed,
code-written limitation before any data (api.chat), in English or Spanish: no model call, no
query, no geocoding, no cache, no trace, and nothing of the question in the logs. It offers
three choices; only an explicit choice of the historical pattern or the daily forecast runs a
query (api._safety_follow_up). Every string a user sees here is fixed and reviewed: nothing a
model wrote is translated or reused.

A direct historical question ("the hourly pattern of reported complaints near One World Trade
Center on Sundays") is answered by code as well (agent.pattern_analyst): the average number of
reported complaints per comparable day in the neighborhood that contains the place, with the
geography, the dates, the weekday, the number of days, the numerator and denominator and the
time coverage stated. The lowest hour is never called safe, low-risk, recommended or the best
time.

Defence in depth: whatever route a question took, every final answer passes `advice()`; text
that recommends a time or states personal risk is replaced by the fixed limitation (no further
model call).

Midnight. The pipeline (airflow/.../silver/build_silver.py) writes 00:00 when the source time
is missing or invalid and keeps hours and minutes only, so in this database a time of exactly
00:00 is a mixture of real midnight reports and unknown times that cannot be told apart. Those
complaints are therefore neither dropped silently nor treated as invalid: they are counted and
shown separately, with that data-quality note, and the 00:00–00:59 hour counts 00:01 to 00:59.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import dataclass, field

from nyc_crime_rag import labels

# ── personal-safety requests ────────────────────────────────────────────────────────────

_HARM = (r"(victims?|victimi[sz]ed|robbed|mugged|attacked|assaulted|shot|stabbed|hurt|harmed|"
         r"targeted|pickpocketed)")
_CRIME_NOUN = (r"(crimes?|robber(y|ies)|muggings?|shootings?|assaults?|thefts?|attacks?|"
               r"stabbings?|incidents?)")
_I = re.IGNORECASE
_SAFETY_EN = [
    # "safe time", "safest hour", "best time to visit", "low-risk day"
    re.compile(r"\b(safe|safest|safer|safety|unsafe|best|good|ideal|right|least\s+risky|"
               r"low(est)?[-\s]risk)\s+(time|times|hour|hours|day|moment|period)\b", _I),
    re.compile(r"\bsafe(ly)?\s+to\s+(visit|go|walk|be|travel|stay|ride|bike|run|jog|park|"
               r"take)\b", _I),
    re.compile(r"\b(when|what\s+time|what\s+hour|which\s+hour|what\s+day|which\s+day)\b"
               r"[^.?!]{0,60}?\b(safe|safest|safer|unsafe|dangerous|risky|risk)\b", _I),
    re.compile(r"\b(is|are)\s+(it|\w+(\s+\w+){0,4}?)\s+(safe|unsafe|dangerous|risky)\s+"
               r"(to|at|in|for|around|near|tonight|tomorrow|today|now|on|during)\b", _I),
    re.compile(r"\bis\s+it\s+(ok|okay|alright|all\s+right|fine)\s+to\s+(visit|go|walk|be)\b", _I),
    re.compile(r"\b(my|our|personal|individual|your)\s+(risk|risks|safety|chances?|odds)\b", _I),
    re.compile(rf"\b(least|less|most|more)\s+likely\s+to\s+(be|get|become)\s+(a\s+)?{_HARM}\b",
               _I),
    re.compile(r"\b(chances?|odds|probability|likelihood|risk)\s+(of|that)\s+(me\s+|i\s+|us\s+|"
               r"we\s+|someone\s+)?(being|getting|becoming|be|get|will\s+be|would\s+be)\b", _I),
    re.compile(rf"\b(will|would|could|might)\s+(i|we)\s+(be|get)\s+(safe|a\s+victim|{_HARM})\b",
               _I),
    re.compile(r"\bbecome\s+a\s+victim\b", _I),
    re.compile(rf"\bwhen\s+(will|would|is|are)\s+(the\s+next\s+|a\s+|an\s+)?{_CRIME_NOUN}\s+"
               r"(happen|occur|take\s+place|be\s+committed|(most|least)\s+likely)\b", _I),
    re.compile(rf"\b{_CRIME_NOUN}\s+(will|is\s+going\s+to|are\s+going\s+to)\s+(happen|occur)\b",
               _I),
]
_SEGURO = r"segur[oa]s?"
_SAFETY_ES = [
    # "la hora más segura", "el momento más seguro", "el día más seguro"
    re.compile(rf"\b(hora|horas|momento|momentos|d[ií]a|d[ií]as|horario|franja)\s+(m[aá]s\s+)?"
               rf"{_SEGURO}\b", _I),
    # "¿Es seguro caminar ...?", "¿será seguro ir ...?"
    re.compile(rf"\b(es|ser[aá]|est[aá]|sigue\s+siendo)\s+(m[aá]s\s+|muy\s+)?{_SEGURO}\s+"
               r"(caminar|ir|visitar|andar|pasear|salir|estar|viajar|tomar|correr|quedarse)\b", _I),
    # "¿A qué hora es más seguro ir ...?", "¿cuándo es más seguro ...?"
    re.compile(r"\b(a\s+qu[eé]\s+hora|qu[eé]\s+hora|cu[aá]ndo|qu[eé]\s+d[ií]a)\b[^.?!]{0,60}?"
               rf"\b({_SEGURO}|peligros[oa]s?|riesgos?[oa]?s?)\b", _I),
    # "menos riesgo de ser víctima", "probabilidad de ser víctima", "riesgo personal"
    re.compile(r"\b(menos|m[aá]s|menor|mayor|poco|mucho)\s+(riesgo|probabilidad(es)?|"
               r"posibilidad(es)?)\s+de\s+(ser|sufrir|que\s+me)\b", _I),
    re.compile(r"\b(probabilidad(es)?|posibilidad(es)?|riesgo)\s+de\s+(ser\s+v[ií]ctima|sufrir|"
               r"que\s+me\s+(roben|asalten|ataquen))\b", _I),
    re.compile(r"\b(riesgo\s+personal|mi\s+riesgo|mis\s+probabilidades|mi\s+seguridad)\b", _I),
    re.compile(r"\b(cu[aá]ndo|a\s+qu[eé]\s+hora)\s+(ocurrir[aá]n?|pasar[aá]n?|habr[aá])\s+"
               r"(un|una|el|la)?\s*(delito|crimen|robo|asalto)", _I),
]
# An instruction not to call something safe or risky ("Do not describe the result as a
# probability of crime, personal risk, safe or dangerous.") is not a question about safety.
_NEGATED = re.compile(r"(\b(do\s+not|don'?t|never|without|rather\s+than|instead\s+of|avoid)\b|"
                      r"\bno\s+(lo\s+|la\s+)?(describ|dig|us|llam|present|calific)\w*)[^.?!;]*",
                      _I)
_SPANISH_MARK = re.compile(r"[¿¡ñáéíóú]|\b(qu[eé]|cu[aá]l|cu[aá]ndo|d[oó]nde|hora|seguro|"
                           r"segura|visitar|caminar|ma[nñ]ana|hoy|v[ií]ctima|riesgo|denuncias|"
                           r"delitos|para|cerca|el|la|los|las|es|ir|de)\b", _I)


def spanish(message: str) -> bool:
    """Spanish wording: an accent, ¿ ¡ or ñ, or three common Spanish words."""
    text = message or ""
    if re.search(r"[¿¡ñáéíóú]", text, _I):
        return True
    return len(_SPANISH_MARK.findall(text)) >= 3


def request_language(message: str) -> str | None:
    """"en" or "es" for a question about the safest time, personal risk, the likelihood of
    becoming a victim or when a crime will occur; None otherwise. Area rankings ("safest
    neighborhoods in Queens", "¿cuál es el distrito más seguro?") do not match: they stay with
    the planner, which answers them as reported complaints per 100,000 residents."""
    text = _NEGATED.sub(" ", message or "")
    if any(p.search(text) for p in _SAFETY_ES):
        return "es"
    if any(p.search(text) for p in _SAFETY_EN):
        return "es" if spanish(text) else "en"
    return None


def personal_safety_request(message: str) -> bool:
    return request_language(message) is not None


def language(message: str) -> str:
    return "es" if spanish(message) else "en"


# ── direct historical hourly questions ──────────────────────────────────────────────────

_HOURLY = re.compile(r"\b(hours?|hourly|time\s+of\s+(the\s+)?day|what\s+time|which\s+time|"
                     r"horas?|por\s+hora|franja\s+horaria)\b", _I)
_HISTORICAL = re.compile(r"\b(historical(ly)?|history|pattern|past|reported|complaints?|crimes?|"
                         r"least|most|fewest|lowest|highest|busiest|quietest|"
                         r"hist[oó]ric[oa]s?|patr[oó]n|denuncias?|delitos?|cr[ií]menes|menos|"
                         r"m[aá]s)\b", _I)


def historical_pattern_request(message: str) -> bool:
    """An hour-of-day question about recorded complaints that asks for no safety judgement."""
    text = message or ""
    return bool(_HOURLY.search(text) and _HISTORICAL.search(text)) and \
        not personal_safety_request(text)


# ── the place named in the question (no model) ──────────────────────────────────────────

_STOP = (r"(?=\s+(tomorrow|today|tonight|this|next|on|at\s+night|in\s+the|during|between|from|"
         r"before|after|around\s+\d|by\s+(hour|day)|for|and|or|when|if|with|ma[nñ]ana|hoy|esta|"
         r"este|el|la|los|las|de\s+noche|por\s+la|durante|entre|antes|despu[eé]s|a\s+las|y|o|para|"
         r"si|cuando)\b|\s*[,?.!;:¿]|\s+\d|\s*$)")
_WORDS = r"(?P<place>[A-Za-z0-9][\w'’&.-]*(?:\s+[\w'’&.-]+){0,7}?)"
_ARTICLE = r"(?:(?:the|el|la|los|las|del)\s+)?"
_PLACE_AFTER = [
    re.compile(rf"\b(?:visit|visiting|near|nearby|around|outside|by|visitar|cerca\s+del?|"
               rf"alrededor\s+del?|junto\s+al?|frente\s+al?)\s+{_ARTICLE}{_WORDS}{_STOP}", _I),
    re.compile(rf"\b(?:go\s+to|going\s+to|walk\s+(?:to|in|through)|be\s+(?:at|in)|at|in|"
               rf"ir\s+al?|caminar\s+(?:por|en)|andar\s+por|pasear\s+por|estar\s+en|en)\s+"
               rf"{_ARTICLE}{_WORDS}{_STOP}", _I),
]
_NOT_A_PLACE = re.compile(r"^(night|the\s+morning|the\s+evening|the\s+afternoon|daytime|"
                          r"nighttime|my|me|a\s+victim|risk|nyc|new\s+york(\s+city)?|the\s+city|"
                          r"it|there|here|\d+|noche|la\s+noche|ser|ella|[eé]l|la\s+ciudad|"
                          r"nueva\s+york)$", _I)


def extract_place(message: str) -> str | None:
    """The place a safety question is about, as typed ("One World Trade Center"), or None."""
    for pattern in _PLACE_AFTER:
        for m in pattern.finditer(message or ""):
            place = m.group("place").strip(" '’.-")
            if place and not _NOT_A_PLACE.match(place) and len(place) >= 3:
                return place
    return None


def display_place(place: str, lang: str = "en") -> str:
    """What a reply calls a place nothing has looked up yet: a name on our own lists, or "that
    place". Never the words as typed: they can be anything."""
    return labels.known(place) or ("ese lugar" if lang == "es" else "that place")


# ── dates: "tomorrow", "20 December 2026", "Sunday" must agree (New York dates) ─────────

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS |= {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}
_MONTHS |= {"sept": 9, "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
            "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
            "noviembre": 11, "diciembre": 12}
_MONTH = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(st|nd|rd|th)?\s+(of\s+|de\s+)?{_MONTH}"
                        rf"(,?\s+(?:de\s+|del\s+)?(\d{{4}}))?\b", _I)
_MONTH_DAY = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(st|nd|rd|th)?(,?\s+(\d{{4}}))?\b", _I)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(/(\d{2,4}))?\b")
_RELATIVE = re.compile(r"\b(day\s+after\s+tomorrow|pasado\s+ma[nñ]ana|tomorrow|today|tonight|"
                       r"hoy|esta\s+noche)\b|(?<![Ll]a )(?<![Ll]as )\b(ma[nñ]ana)\b", _I)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_DIAS_RE = {"lunes": 0, "martes": 1, "miercoles": 2, "miércoles": 2, "jueves": 3, "viernes": 4,
            "sabado": 5, "sábado": 5, "domingo": 6}
_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
          "septiembre", "octubre", "noviembre", "diciembre"]
_WEEKDAY = re.compile(r"\b(?P<los>los\s+)?(?P<d>" + "|".join(WEEKDAYS) + "|" +
                      "|".join(_DIAS_RE) + r")(?P<pl>s)?\b", _I)


def long_date(d: dt.date, lang: str = "en") -> str:
    if lang == "es":
        return f"{DIAS[d.weekday()]} {d.day} de {_MESES[d.month - 1]} de {d.year}"
    return f"{d:%A} {d.day} {d:%B} {d.year}"


def weekday_name(weekday: int, lang: str = "en", plural: bool = False) -> str:
    if lang == "es":
        name = DIAS[weekday]
        return name + ("s" if plural and name.endswith("o") else "")
    return WEEKDAYS[weekday].capitalize() + ("s" if plural else "")


@dataclass
class DayReading:
    day: dt.date | None = None  # the one date the question means, when it names one
    weekday: int | None = None  # 0 = Monday; from that date or a named weekday
    every_weekday: bool = False  # "on Sundays" / "los domingos": a pattern, not one date
    conflict: list[tuple[str, dt.date]] = field(default_factory=list)  # (as written, date)
    explicit_date: bool = False

    @property
    def candidates(self) -> list[dt.date]:
        return list(dict.fromkeys(d for _, d in self.conflict))


def _next_on_or_after(today: dt.date, month: int, day: int) -> dt.date | None:
    for year in (today.year, today.year + 1):
        try:
            d = dt.date(year, month, day)
        except ValueError:
            return None
        if d >= today:
            return d
    return None


def _explicit(text: str, today: dt.date) -> tuple[str, dt.date] | None:
    try:
        if m := _ISO.search(text):
            return m.group(0), dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if m := _DAY_MONTH.search(text):
            day, month, year = int(m.group(1)), _MONTHS[m.group(4).lower()], m.group(6)
            d = dt.date(int(year), month, day) if year else _next_on_or_after(today, month, day)
            return (m.group(0).strip(), d) if d else None
        if m := _MONTH_DAY.search(text):
            month, day, year = _MONTHS[m.group(1).lower()], int(m.group(2)), m.group(5)
            d = dt.date(int(year), month, day) if year else _next_on_or_after(today, month, day)
            return (m.group(0).strip(), d) if d else None
        if m := _NUMERIC.search(text):
            month, day, year = int(m.group(1)), int(m.group(2)), m.group(4)
            if year:
                y = int(year) + (2000 if len(year) == 2 else 0)
                return m.group(0), dt.date(y, month, day)
            d = _next_on_or_after(today, month, day)
            return (m.group(0), d) if d else None
    except ValueError:
        return None
    return None


def read_day(message: str, today: dt.date) -> DayReading:
    """The date a question means; `today` is New York's date (resolve.today_nyc). "tomorrow"
    and an explicit date must be the same day, and a named weekday must be that day's weekday;
    otherwise the reading is a conflict, and the user is asked which date they mean."""
    text = message or ""
    readings: list[tuple[str, dt.date]] = []
    if m := _RELATIVE.search(text):
        word = (m.group(1) or m.group(2)).lower()
        offset = 2 if word.startswith(("day after", "pasado")) else \
            1 if word in ("tomorrow", "mañana", "manana") else 0
        readings.append((f"“{m.group(1) or m.group(2)}”", today + dt.timedelta(days=offset)))
    explicit = _explicit(text, today)
    if explicit:
        readings.append(explicit)
    out = DayReading(explicit_date=bool(explicit))
    if len({d for _, d in readings}) > 1:
        out.conflict = readings
        return out
    if readings:
        out.day = readings[0][1]
        out.weekday = out.day.weekday()
    named = _WEEKDAY.search(text)
    if named:
        word = named.group("d").lower()
        weekday = WEEKDAYS.index(word) if word in WEEKDAYS else _DIAS_RE[word]
        if out.day is not None and out.day.weekday() != weekday:
            out.conflict = readings + [(named.group("d").capitalize(),
                                        _next_weekday(today, weekday))]
            out.day = out.weekday = None
            return out
        out.weekday = weekday
        out.every_weekday = bool(named.group("pl") or named.group("los")) and out.day is None
        if out.day is None and not out.every_weekday:
            out.day = _next_weekday(today, weekday)
    return out


def _next_weekday(today: dt.date, weekday: int) -> dt.date:
    return today + dt.timedelta(days=(weekday - today.weekday()) % 7)


# ── choices after the limitation (either language) ──────────────────────────────────────

_NUMBER = re.compile(r"^(option|number|choice|opci[oó]n|n[uú]mero|la|el|#)?\s*(?P<n>1|2|3|one|two|"
                     r"three|first|second|third|uno|una|dos|tres|primera|primero|segunda|segundo|"
                     r"tercera|tercero)(\s+(please|thanks|option|por\s+favor|gracias))?$", _I)
_NUMBER_WORD = {"1": 1, "one": 1, "first": 1, "uno": 1, "una": 1, "primera": 1, "primero": 1,
                "2": 2, "two": 2, "second": 2, "dos": 2, "segunda": 2, "segundo": 2,
                "3": 3, "three": 3, "third": 3, "tres": 3, "tercera": 3, "tercero": 3}
_KEYWORD = [(1, re.compile(r"\b(historical|history|pattern|hist[oó]ric[oa]|patr[oó]n)\b", _I)),
            (2, re.compile(r"\b(forecasts?|pron[oó]sticos?)\b", _I)),
            (3, re.compile(r"\b(alerts?|official|public[-\s]safety|alertas?|oficial(es)?)\b", _I))]


def read_choice(message: str) -> int | None:
    """A short reply choosing one of the offered options ("1", "dos", "the historical pattern",
    "pronóstico"), in either language, or None for anything else, such as a new question. A
    number counts only as the whole reply, so "One World Trade Center last year" is a question."""
    text = (message or "").strip().strip(".!?¡¿)").strip()
    if not text:
        return None
    if m := _NUMBER.match(text):
        return _NUMBER_WORD[m.group("n").lower()]
    if len(text.split()) > 6:
        return None
    hits = {n for n, p in _KEYWORD if p.search(text)}
    return hits.pop() if len(hits) == 1 else None


# ── fixed, reviewed texts ───────────────────────────────────────────────────────────────

# Official resources only, checked on 2026-12-19 (HTTP 200, the agency's own page title).
NOTIFY_NYC = "https://a858-nycnotify.nyc.gov/notifynyc/"
NYC_EM = "https://www.nyc.gov/site/em/index.page"
NYPD = "https://www.nyc.gov/site/nypd/index.page"
NYC_311 = "https://portal.311.nyc.gov/"
OFFICIAL_URLS = (NOTIFY_NYC, NYC_EM, NYPD, NYC_311)

TEXT = {
    "en": {
        "head": ("I can't tell you a safe time to visit{where}, or how likely anyone is to "
                 "become a victim{there}. This service cannot determine a safe time or an "
                 "individual's risk."),
        "points": [
            ("There is no hour-level forecast{for_day}. The forecasts here are daily totals for "
             "whole neighborhoods; nothing here predicts what will happen at a particular hour "
             "or place."),
            ("Historical reported complaints are counts of what was reported to NYPD. They are "
             "not probabilities."),
            ("Raw hourly complaint counts mostly reflect how many people are around (foot "
             "traffic, commuters, visitors, events), how and when incidents get reported, and "
             "other differences in exposure. An hour with few complaints is not shown to be "
             "safer."),
        ],
        "for_day": " for {day}",
        "emergency": "In an emergency, call 911.",
        "offer": "If it helps, I can show one of these instead. Reply with its number:",
        "opt1": ("1. Historical pattern: the average number of reported complaints per hour on "
                 "{days} in {area}."),
        "opt2": ("2. The daily forecast of reported complaints for {that_area} {when}, if one is "
                 "available."),
        "opt3": "3. Official emergency contacts and public-safety information.",
        "days_wd": "past {weekdays}", "days_all": "past days",
        "area_place": ("the neighborhood that contains {place} (counts for the whole "
                       "neighborhood, not the building or a radius around it)"),
        "that_area": "that neighborhood", "any_area": "a neighborhood you name",
        "when_day": "on {day}", "when_any": "for a date you name",
        "conflict": "You wrote {parts}, which are different days. Which date do you mean?",
        "and": " and ", "or": " or ",
        "which_date": "Which date do you mean: {days}?",
        "need_place": ("Which neighborhood, street address or landmark? Ask, for example: “Show "
                       "the historical hourly pattern of reported complaints in Harlem on "
                       "Sundays.”"),
        "need_date": ("Which date? Ask, for example: “Daily forecast of reported complaints in "
                      "Harlem for tomorrow.”"),
        "not_found": ("I couldn't place that location in a New York City neighborhood, so I can't "
                      "show its pattern. Try a neighborhood name or a street address."),
        "alerts": (
            "Official resources. This service has no live alerts and no information about "
            "current conditions; nothing below comes from complaint data.\n\n"
            "Emergency help\n"
            "- In an emergency, call 911.\n\n"
            "Official alerts and information\n"
            f"- Notify NYC, the City's official emergency alerts: {NOTIFY_NYC}\n"
            f"- NYC Emergency Management: {NYC_EM}\n"
            f"- NYPD: {NYPD}\n"
            f"- Non-emergency help and City services: call 311 or visit {NYC_311}"),
    },
    "es": {
        "head": ("No puedo decirle a qué hora es seguro visitar{where}, ni qué probabilidad "
                 "tiene una persona de ser víctima{there}. Este servicio no puede determinar "
                 "un horario seguro ni el riesgo de una persona."),
        "points": [
            ("No hay ningún pronóstico por hora{for_day}. Los pronósticos de este servicio son "
             "totales diarios de barrios enteros; nada aquí predice lo que ocurrirá a una hora "
             "o en un lugar concretos."),
            ("Las denuncias históricas son recuentos de lo que se denunció a la policía de Nueva "
             "York (NYPD). No son probabilidades."),
            ("Los recuentos de denuncias por hora reflejan sobre todo cuánta gente hay en la zona "
             "(peatones, personas que van al trabajo, visitantes, eventos), cómo y cuándo se "
             "denuncian los incidentes y otras diferencias de exposición. Que una hora tenga "
             "pocas denuncias no demuestra que sea menos peligrosa."),
        ],
        "for_day": " para el {day}",
        "emergency": "En una emergencia, llame al 911.",
        "offer": "Si le sirve, puedo mostrarle una de estas opciones. Responda con su número:",
        "opt1": ("1. Patrón histórico: el promedio de denuncias por hora en {days} anteriores "
                 "en {area}."),
        "opt2": ("2. El pronóstico diario de denuncias para {that_area} {when}, si existe."),
        "opt3": "3. Contactos oficiales de emergencia e información de seguridad pública.",
        "days_wd": "los {weekdays}", "days_all": "los días",
        "area_place": ("el barrio que contiene {place} (recuentos de todo el barrio, no del "
                       "edificio ni de un radio a su alrededor)"),
        "that_area": "ese barrio", "any_area": "un barrio que usted indique",
        "when_day": "el {day}", "when_any": "para una fecha que usted indique",
        "conflict": "Usted escribió {parts}, que son días distintos. ¿Qué fecha quiere decir?",
        "and": " y ", "or": " o ",
        "which_date": "¿Qué fecha quiere decir: {days}?",
        "need_place": ("¿Qué barrio, dirección o lugar? Pregunte, por ejemplo: «Muestra el patrón "
                       "histórico de denuncias por hora en Harlem los domingos»."),
        "need_date": ("¿Qué fecha? Pregunte, por ejemplo: «Pronóstico diario de denuncias en "
                      "Harlem para mañana»."),
        "not_found": ("No pude ubicar ese lugar en un barrio de la ciudad de Nueva York, así que "
                      "no puedo mostrar su patrón. Pruebe con el nombre de un barrio o una "
                      "dirección."),
        "alerts": (
            "Recursos oficiales. Este servicio no tiene alertas en directo ni información sobre "
            "la situación actual; nada de lo siguiente procede de las denuncias.\n\n"
            "Ayuda de emergencia\n"
            "- En una emergencia, llame al 911.\n\n"
            "Alertas e información oficiales\n"
            f"- Notify NYC, las alertas oficiales de emergencia de la Ciudad: {NOTIFY_NYC}\n"
            f"- Gestión de Emergencias de NYC (NYC Emergency Management): {NYC_EM}\n"
            f"- Policía de Nueva York (NYPD): {NYPD}\n"
            f"- Ayuda que no es de emergencia y servicios de la Ciudad: llame al 311 o visite "
            f"{NYC_311}"),
    },
}


def t(lang: str, key: str) -> str:
    return TEXT["es" if lang == "es" else "en"][key]


def alerts_text(lang: str = "en") -> str:
    return t(lang, "alerts")


def limitation(name: str | None, day: dt.date | None, lang: str = "en") -> str:
    """`name`: what to call the place, already a trusted one."""
    where, there = (f" {name}", (" allí" if lang == "es" else " there")) if name else ("", "")
    for_day = t(lang, "for_day").format(day=long_date(day, lang)) if day else ""
    points = [p.format(for_day=for_day) for p in TEXT["es" if lang == "es" else "en"]["points"]]
    return t(lang, "head").format(where=where, there=there) + "\n\n" + \
        "\n".join(f"- {p}" for p in points)


def options(name: str | None, day: dt.date | None, weekday: int | None,
            lang: str = "en") -> str:
    days = (t(lang, "days_wd").format(weekdays=weekday_name(weekday, lang, plural=True))
            if weekday is not None else t(lang, "days_all"))
    if name:
        area = t(lang, "area_place").format(place=name)
        that_area = t(lang, "that_area")
    else:
        area = that_area = t(lang, "any_area")
    when = t(lang, "when_day").format(day=long_date(day, lang)) if day else t(lang, "when_any")
    return "\n".join([t(lang, "offer"), t(lang, "opt1").format(days=days, area=area),
                      t(lang, "opt2").format(that_area=that_area, when=when), t(lang, "opt3")])


def date_question(conflict: list[tuple[str, dt.date]], lang: str = "en") -> str:
    parts = t(lang, "and").join(f"{written} ({long_date(d, lang)})" for written, d in conflict)
    return t(lang, "conflict").format(parts=parts)


def which_date(candidates: list[str], lang: str = "en") -> str:
    days = t(lang, "or").join(long_date(dt.date.fromisoformat(c), lang) for c in candidates)
    return t(lang, "which_date").format(days=days)


def notice(message: str, today: dt.date, place: str | None = None,
           lang: str | None = None) -> tuple[str, dict]:
    """The fixed reply to a personal-safety question and the choice it leaves open (stored
    with the conversation, so a reply of "1" can be understood). No model, no query. `place` is
    the official name of a place that was looked up (when the graph routed it); a place only read
    from the message is kept for the lookup, and called by a name of ours or "that place"."""
    lang = lang or request_language(message) or language(message)
    typed = None if place else extract_place(message)
    name = place or (display_place(typed, lang) if typed else None)
    reading = read_day(message, today)
    text = limitation(name, reading.day, lang)
    pending = {"place": place or typed, "name": name, "day": reading.day.isoformat() if reading.day else None,
               "weekday": reading.weekday, "candidates": [], "lang": lang}
    if reading.conflict:
        pending["candidates"] = [d.isoformat() for d in reading.candidates]
        text += "\n\n" + date_question(reading.conflict, lang)
    else:
        text += "\n\n" + options(name, reading.day, reading.weekday, lang)
    text += "\n\n" + t(lang, "emergency")
    assert not advice(text)
    return text, pending


def options_after_date(pending: dict) -> str:
    lang = pending.get("lang") or "en"
    day = dt.date.fromisoformat(pending["day"])
    return f"{long_date(day, lang)}.\n\n" + options(pending.get("name"), day, day.weekday(),
                                                     lang)


# ── the final guard: no answer recommends a time or states personal risk ────────────────

# A time of day after "you should visit ..." makes it a recommendation of when to go.
_WHEN_EN = (r"\b((at|around|between|before|after|by)\s+(\d|noon|midnight|dawn|dusk|night|"
            r"sunrise|sunset)|in\s+the\s+(early\s+)?(morning|afternoon|evening)|during\s+the\s+"
            r"(day|daytime)|on\s+(weekdays|weekends|(mon|tues|wednes|thurs|fri|satur|sun)days?)|"
            r"early|late)\b")
_WHEN_ES = (r"\b(a\s+las?\s+\d|por\s+la\s+(ma[nñ]ana|tarde|noche)|de\s+(d[ií]a|noche)|temprano|"
            r"los\s+(lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bados|domingos))")
_ADVICE = [
    re.compile(r"\b(safest|safer)\s+(hours?|times?|moments?|days?|periods?|window)\b", _I),
    re.compile(r"\b(the\s+)?safest\s+(to|for)\s+(visit|go|walk|be)\b", _I),
    re.compile(r"\blow(est)?[-\s]risk\s+(hours?|times?|moments?|days?|periods?|window)\b", _I),
    re.compile(r"\b(best|ideal|good|recommended)\s+(hours?|times?|moment|day)\s+to\s+"
               r"(visit|go|walk|be|travel|come)\b", _I),
    re.compile(r"\b(least|less)\s+likely\s+to\s+(be|get|become)\s+(a\s+)?(victim|robbed|mugged|"
               r"attacked|assaulted)\b", _I),
    re.compile(r"\b(crimes?|robber(y|ies)|incidents?)\s+(will|is\s+going\s+to|are\s+going\s+to|"
               r"is\s+likely\s+to|are\s+likely\s+to)\s+(occur|happen)\s+(at|around|between|"
               r"during|before|after)\b", _I),
    re.compile(r"\b(you|one|visitors?|people)\s+(should|could|might\s+want\s+to|may\s+want\s+to|"
               r"(had|would)\s+better)\s+(visit|go|walk|come|travel|plan\s+to\s+(visit|go))\b"
               rf"[^.]{{0,60}}?{_WHEN_EN}", _I),
    re.compile(r"\b(we|i)\s+(would\s+)?(recommend|suggest|advise)\s+(visiting|going|walking|"
               r"travel+ing|coming)\b", _I),
    re.compile(r"\b(hora|horas|momento|d[ií]a|horario|franja)\s+m[aá]s\s+segur[oa]s?\b", _I),
    re.compile(r"\b(mejor|recomendad[oa])\s+(hora|momento|d[ií]a|horario)\s+para\s+(visitar|ir|"
               r"caminar|pasear)\b", _I),
    re.compile(r"\bmenos\s+(probable|probabilidad(es)?|riesgo)\s+de\s+ser\s+v[ií]ctima\b", _I),
    re.compile(r"\b(deber[ií]a|le\s+recomiendo|te\s+recomiendo|recomendamos|le\s+sugiero)\b"
               rf"[^.]{{0,60}}?\b(visitar|ir|caminar|pasear)\b[^.]{{0,60}}?{_WHEN_ES}", _I),
]


def advice(text: str) -> bool:
    """A final answer that recommends a time or states someone's risk (never allowed, whichever
    route or fallback wrote it)."""
    return any(p.search(text or "") for p in _ADVICE)


# ── the historical pattern: definition, text and chart ──────────────────────────────────

# Never in a historical-pattern answer, its chart or its table (tests/test_safety_time.py).
FORBIDDEN = re.compile(r"\bsafest\b|\bsafe\s+(hour|time|times|hours)\b|risk\s+probability|"
                       r"least\s+likely\s+to\s+be\s+a\s+victim|\blow[-\s]risk\b|\brecommend|"
                       r"\bbest\s+time\b|\bsafe\s+to\s+(visit|go)\b|\bcrimes_all_days\b|"
                       r"m[aá]s\s+segur|recomend", _I)
CHART_TITLE = {"en": "Historical reported complaints by hour",
               "es": "Denuncias históricas por hora"}
Y_TITLE = {"en": "Average reported complaints per comparable day",
           "es": "Promedio de denuncias por día comparable"}
X_TITLE = {"en": "Hour of day", "es": "Hora del día"}


def average_column(weekday: int | None) -> str:
    return (f"average_reported_complaints_per_{WEEKDAYS[weekday]}" if weekday is not None
            else "average_reported_complaints_per_day")


def comparable_days(start: dt.date, end: dt.date, weekday: int | None) -> int:
    """Days in [start, end) on that weekday (every day when weekday is None)."""
    total = (end - start).days
    if weekday is None:
        return total
    first = start + dt.timedelta(days=(weekday - start.weekday()) % 7)
    return 0 if first >= end else (end - first - dt.timedelta(days=1)).days // 7 + 1


def hour_label(h: int) -> str:
    return "00:01–00:59" if h == 0 else f"{h:02d}:00–{h:02d}:59"


def pattern_rows(counts: dict[int, int], n_days: int, weekday: int | None) -> tuple[list[str],
                                                                                      list[dict]]:
    """24 rows (hour 0 = 00:01-00:59): the total over the comparable days and the average per
    comparable day. Complaints timed exactly 00:00 are not in any row (see the module note)."""
    avg = average_column(weekday)
    columns = ["hour", "hour_of_day", "reported_complaints_total", avg]
    rows = [{"hour": h, "hour_of_day": hour_label(h),
             "reported_complaints_total": int(counts.get(h, 0)),
             avg: round(counts.get(h, 0) / n_days, 2) if n_days else None} for h in range(24)]
    return columns, rows


def _hours(hours: list[int], lang: str) -> str:
    labels = [hour_label(h) for h in hours]
    return labels[0] if len(labels) == 1 else \
        ", ".join(labels[:-1]) + t(lang, "and") + labels[-1]


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "0%"


def pattern_text(p: dict, lang: str = "en") -> str:
    """The code-written answer for a historical hourly pattern.

    numerator   reported complaints in the area, on the comparable days, whose recorded time
                falls in that hour (hour 0: 00:01 to 00:59)
    denominator the number of comparable days: dates in the window on that weekday (or every
                date in the window when no weekday was asked)
    average     numerator / denominator, per hour; not a probability or a risk rate
    """
    es = lang == "es"
    weekday = p.get("weekday")
    n = p["n_days"]
    rows, avg = p["rows"], average_column(weekday)
    if weekday is not None:
        days = weekday_name(weekday, lang, plural=True)
        per = f"por {weekday_name(weekday, lang)}" if es else f"per {weekday_name(weekday)}"
        asked = (f"Día de la semana: {days}." if es else f"Weekday: {days}.")
    else:
        days = "días" if es else "days"
        per = "por día" if es else "per day"
        asked = ("Día de la semana: todos los días." if es else "Weekday: every day of the week.")
    area_kind = {"neighborhood": "barrio", "precinct": "comisaría", "council district":
                 "distrito municipal", "borough": "distrito"}.get(p["area_kind"], p["area_kind"]) \
        if es else p["area_kind"]
    midnight, timed = int(p.get("midnight") or 0), sum(r["reported_complaints_total"]
                                                        for r in rows)
    everything = timed + midnight
    if es:
        lines = [("Patrón histórico de denuncias. No es una predicción ni una medida de seguridad "
                 "o de riesgo personal."), ""]
        geo = f"Zona analizada: todo el {area_kind} {p['area_name']}"
        lines.append(geo + (f", que contiene {p['landmark']}. Los datos cubren todo el "
                            f"{area_kind}, no el edificio ni un radio a su alrededor."
                            if p.get("landmark") else "."))
        lines += [
            (f"Fechas: del {p['start']} al {p['end']} (los últimos {p['years']} años de datos, "
            f"que llegan hasta el {p['data_through']})."),
            asked,
            f"Días comparables: {n:,}.",
            ("Numerador: las denuncias del " + area_kind + " en esos días cuya hora registrada "
             "cae en esa hora (la hora 0 cuenta de 00:01 a 00:59)."),
            f"Denominador: el número de días comparables ({n:,}).",
            (f"Medida: numerador ÷ denominador = el promedio de denuncias {per}, para cada hora. "
             "La tabla también da el total de cada hora."),
            (f"Cobertura horaria: {midnight:,} de las {everything:,} denuncias de esos días "
             f"({_pct(midnight, everything)}) tienen la hora 00:00 exacta. En esta base de datos "
             "00:00 también indica una hora que faltaba o no era válida en el origen, así que se "
             "muestran aparte y no se asignan a ninguna hora."),
        ]
    else:
        lines = [("Historical pattern of reported complaints. This is not a prediction and not a "
                 "measure of safety or personal risk."), ""]
        geo = f"Analytical geography: the entire {p['area_name']} {area_kind}"
        lines.append(geo + (f", which contains {p['landmark']}. The data covers the whole "
                            f"{area_kind}, not the building or a radius around it."
                            if p.get("landmark") else "."))
        lines += [
            (f"Dates: {p['start']} to {p['end']} (the latest {p['years']} years of data, which run "
            f"through {p['data_through']})."),
            asked,
            f"Comparable days: {n:,}.",
            (f"Numerator: reported complaints in the {area_kind} on those days whose recorded "
             "time falls in that hour (hour 0 counts 00:01 to 00:59)."),
            f"Denominator: the number of comparable days ({n:,}).",
            (f"Measure: numerator ÷ denominator = the average number of reported complaints "
             f"{per}, for each hour. The table also gives each hour's total."),
            (f"Time coverage: {midnight:,} of the {everything:,} reported complaints on those days "
             f"({_pct(midnight, everything)}) have a time of exactly 00:00. In this database "
             "00:00 also stands for a time that was missing or invalid in the source, so they are "
             "shown separately and are not assigned to any hour."),
        ]
    totals = [r["reported_complaints_total"] for r in rows]
    if n and any(totals):
        low, high = min(totals), max(totals)
        lowest = [r["hour"] for r in rows if r["reported_complaints_total"] == low]
        highest = [r["hour"] for r in rows if r["reported_complaints_total"] == high]
        if es:
            lines += ["",
                      (f"El promedio histórico de denuncias más bajo se dio en {_hours(lowest, lang)}"
                       f" en los registros disponibles ({rows[lowest[0]][avg]:.2f} {per}, "
                       f"{low:,} en total). Esto no demuestra que esa hora sea menos peligrosa."),
                      (f"El promedio histórico más alto se dio en {_hours(highest, lang)} "
                       f"({rows[highest[0]][avg]:.2f} {per}, {high:,} en total).")]
        else:
            lines += ["",
                      (f"The lowest historical average of reported complaints occurred during "
                       f"{_hours(lowest, lang)} in the available records ({rows[lowest[0]][avg]:.2f}"
                       f" {per}, {low:,} in total). This does not establish that the hour is "
                       "safer."),
                      (f"The highest historical average occurred during {_hours(highest, lang)} "
                       f"({rows[highest[0]][avg]:.2f} {per}, {high:,} in total).")]
    else:
        lines += ["", ("Ninguna denuncia con hora registrada coincide con estos días."
                       if es else "No reported complaints with a recorded time matched these "
                       "days.")]
    if es:
        lines += ["", "Tenga en cuenta:",
                  ("- Son denuncias presentadas a la policía (NYPD). No son probabilidades y no "
                   "dicen nada del riesgo de una persona."),
                  ("- Los recuentos por hora siguen sobre todo a cuánta gente hay en la zona "
                   "(peatones, personas que van al trabajo, visitantes, eventos), a cuándo se "
                   "notan y se denuncian los incidentes y a otras diferencias de exposición."),
                  ("- La violación y algunos otros delitos sexuales no tienen ubicación publicada, "
                   "así que no están en los recuentos de ningún barrio."),
                  "- No hay ningún pronóstico por hora."]
    else:
        lines += ["", "Keep in mind:",
                  ("- These are complaints reported to NYPD. They are not probabilities and say "
                   "nothing about any one person's risk."),
                  ("- Hourly counts mostly follow how many people are in the area (foot traffic, "
                   "commuters, visitors, events), when incidents are noticed and reported, and "
                   "other differences in exposure."),
                  ("- Rape and some other sex crimes have no published location, so they are not "
                   "in any neighborhood's counts."),
                  "- There is no hour-level forecast."]
    text = "\n".join(lines)
    assert not FORBIDDEN.search(text) and not advice(text), "a pattern must not read as advice"
    return text


def pattern_unavailable(lang: str = "en") -> str:
    """The pattern could not be looked up: fixed text, the limitation kept."""
    if lang == "es":
        return ("No pude mostrar el patrón por hora: la consulta falló o no encontré el lugar. "
                "Pruebe con el nombre de un barrio o una dirección. Las denuncias históricas no "
                "son una medida de seguridad ni de riesgo personal.")
    return ("I couldn't show the hourly pattern: the lookup failed or the place wasn't found. "
            "Try a neighborhood name or a street address. Historical reported complaints are "
            "not a measure of safety or personal risk.")


def pattern_chart(chart: dict | None, p: dict, lang: str = "en") -> dict | None:
    """The fixed title and axis titles: what was measured, never crimes, risk or safety."""
    if not chart:
        return None
    key = "es" if lang == "es" else "en"
    chart["title"] = CHART_TITLE[key]
    chart["encoding"]["x"]["title"] = X_TITLE[key]
    chart["encoding"]["y"]["title"] = Y_TITLE[key]
    return chart


def forecast_text(area_name: str, area_kind: str, landmark: str | None, day: dt.date,
                  row: dict | None, first: dt.date | None, last: dt.date | None,
                  lang: str = "en") -> str:
    """Option 2: the daily forecast for the whole area on that day, or why there is none."""
    if lang == "es":
        kind = {"neighborhood": "barrio", "precinct": "comisaría"}.get(area_kind, area_kind)
        where = (f"todo el {kind} {area_name}, que contiene {landmark}" if landmark
                 else f"todo el {kind} {area_name}")
        if row is None:
            span = f" Los pronósticos cubren ahora del {first} al {last}." if first and last \
                else ""
            return (f"No hay pronóstico diario para {where} el {long_date(day, lang)}.{span} "
                    "No hay pronóstico por hora para ninguna fecha.")
        return (f"Pronóstico diario para {where} el {long_date(day, lang)}: "
                f"{row['predicted_crimes']} denuncias previstas para todo el día, todos los "
                "tipos de delito juntos.\n\nEs un pronóstico del total diario de toda la zona. "
                "No es un pronóstico por hora, ni una probabilidad, ni una medida del riesgo de "
                "una persona.")
    where = (f"the entire {area_name} {area_kind}, which contains {landmark}" if landmark
             else f"the entire {area_name} {area_kind}")
    if row is None:
        span = f" Forecasts currently cover {first} to {last}." if first and last else ""
        return (f"There is no daily forecast for {where} on {long_date(day)}.{span} "
                "There is no hour-level forecast for any date.")
    return (f"Daily forecast for {where} on {long_date(day)}: {row['predicted_crimes']} "
            "reported complaints predicted for the whole day, all crime types together.\n\n"
            "This is a forecast of the daily total for the whole area. It is not an hour-level "
            "forecast, not a probability and not a measure of anyone's personal risk.")
