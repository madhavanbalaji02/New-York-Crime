"""Limits in the user's words that the plan must hold, or that no query here can apply.

The compiler guarantees that every constraint in the plan reaches the SQL. This module guards the
step before it: a limit the planner dropped is put back when the plan has a field for it, and a
limit no field can express ("on weekends", "at gunpoint", "each day") is declined by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nyc_crime_rag import accounting, constraints, counted, dates, meaning, scope, semantic
from nyc_crime_rag.compiler import Unsupported
from nyc_crime_rag.resolve import dates_in
from nyc_crime_rag.resolve import today_nyc as resolve_today

_CLOCK = r"\d{1,2}(?::\d{2})?\s*(?:[ap]\.?\s?m\b\.?|o['’]?clock)"
_WEEKDAY = r"(?:(?:mon|tues|wednes|thurs|fri|satur|sun)days?|lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bados?|domingos?)"
_TIME, _DAYS, _MEANS = "I can't limit a figure to a time of day", "I can't limit a figure to certain days", "I can't work out averages"
_GUN, _DEAD = "the complaint records here do not say whether a weapon was used", "the records here do not say whether anyone was hurt or killed"
_NOT_SAID = "the complaint records here have no field for {}"
_NO_FIELD = [(re.compile(rx, re.IGNORECASE), what, offer) for rx, what, offer in (
    ((rf"\b(?:(?:over|mid)?nights?|night[\s-]?time|midnight|dark|dawn|dusk|noon|mornings?|afternoons?|evenings?|day\s?time|"
     rf"during\s+the\s+day(?!s)|rush\s+hour|(?:school|business|work(?:ing)?|office)\s+hours|after\s+hours|{_CLOCK}|"
     r"noches?|madrugada|por\s+la\s+(?:tarde|ma[nñ]ana)|mediod[ií]a|medianoche)\b"),
     _TIME, "I can show it for each hour of the day."),
    ((rf"\b(?:week[\s-]?ends?|weekdays?|work\s?days?|(?:working|business|school|hot|cold|rainy|snowy|sunny|warm)\s+days?|{_WEEKDAY}|"
     r"holidays?|christmas|thanksgiving|halloween|new\s+year['’]?s|fin(?:es)?\s+de\s+semana)\b"),
     _DAYS, "I can show it for each day of the week."),
    ((r"\b(?:(?:each|every|per|single|individual)\s+(?:single\s+)?(?:day|date|week)(?!\s+of\s+the)|daily|weekly|day\s+by\s+day|"
     r"week\s+by\s+week|by\s+(?:day|date|week)(?!\s+of|day)|cada\s+(?:d[ií]a|semana)|per\s+quarter|by\s+quarter|quarterly)\b"),
     "I can't break a figure down by single day, week or quarter", "I can show it by month, day of the week or hour."),
    ((r"\b(?:gun\s?point|knife\s?point|armed|unarmed|guns?|firearms?|handguns?|pistols?|rifles?|kni(?:fe|ves)|weapons?|stabb(?:ed|ings?)|"
     r"mano\s+armada|armas?|pistolas?|cuchillos?)\b"),
     _GUN, "I can give the figure for all of them."),
    ((r"\b(?:fatal(?:ly|ities)?|non[\s-]?fatal|lethal|deadly|killed|kill(?:ing|s)?|dead|injur(?:y|ies|ed)|wounded|hospitali[sz]ed|died|dies|deaths?|"
     r"muert[oa]s?|murieron|herid[oa]s?)\b"), _DEAD, "I can count murders or shooting incidents."),
    ((r"\b(?:le(?:d|ads?|ading)|result(?:s|ed|ing)?|end(?:s|ed|ing)?)\s+(?:to|in|with)\s+(?:an?\s+|any\s+)?arrests?\b|\b(?:without|with)\s+(?:an?\s+|any\s+)?arrests?(?!\s+(?:rate|data|record|figure|count|number|total))\b|"
      r"\b(?:no\s*(?:body|\s+one)|someone)\s+(?:was|got)\s+arrested\b"),
     "the data does not link a complaint to an arrest", "I can give arrests per 100 complaints."),
    (r"\b(?:solved|unsolved|cleared|clearance|convict(?:ed|ions?)|charged|dismissed|prosecuted|sentenced)\b",
     "the data does not say how a case ended", "I can give arrests per 100 complaints."),
    ((r"\b(?:domestic|hate\s+crimes?|bias[\s-]motivated|bias\s+crimes?|gang[\s-]?related|gangs?|homeless|tourists?|immigrants?|off[\s-]?duty|"
     r"mentally\s+ill|repeat\s+offenders?|(?!drug|crime|weapon)\w+[\s-](?:related|fuell?ed|induced|motivated)|"
     r"drug[\s-]?(?:fuell?ed|induced|motivated)|drug[\s-]?related\s+(?!arrest|crime|complaint|offen|incident|charge)\w+)\b"), _NOT_SAID, "I can give the figure without it."),
    ((r"\b(?:blacks?|whites?|hispanics?|latin[oa]s?|latinx|asians?|african[\s-]americans?|caucasians?|native\s+americans?|pacific\s+islanders?|"
      r"negr[oa]s?|blanc[oa]s?|asi[aá]tic[oa]s?|hispan[oa]s?)\b"),
     "I can't limit a figure to one race", "I can show victim or suspect profiles by race."),
    ((r"\b(?:more|fewer|less|greater|m[aá]s|menos)\s+(?:than|de|que)\s+\$?\d[\d,.]*|\b(?:at\s+(?:least|most)|al\s+menos|exceed(?:s|ed|ing)?)\s+\$?\d[\d,.]*|"
      r"\b(?:over|under|above|below|worth|valued\s+at)\s+\$?\d[\d,.]*|\$\s?\d[\d,.]*|\b\d+\s+or\s+(?:more|fewer|less)\b"),
     "I can't keep only what is above or below a number", "I can give the full list, ranked, or the total."),
    ((r"\b(?:car[\s-]?jack\w*|pick[\s-]?pocket\w*|identity\s+theft\w*|porch\s+pira\w*|home\s+invasions?|road\s+rage|domestic\s+violence|elder\s+abuse|"
      r"human\s+trafficking|stalking|car\s+break[\s-]?ins?|break[\s-]?ins?\s+(?:to|into|of)\s+(?:cars?|vehicles?)|smash[\s-]and[\s-]grabs?|(?:purse|chain|phone|bag)[\s-]?snatch\w*|hit[\s-]and[\s-]runs?|cyber\s?crimes?|graffiti|looting)\b"),
     "the data does not record that as a crime type of its own", "I can give the wider crime type it is recorded under, if you name it."),
    ((r"\bby\s+(?:streets?|blocks?|address(?:es)?|premises|location\s+types?|weapons?|zip|zip\s+codes?|motives?)\b|"
     r"\b(?:which|what)\s+(?:streets?|blocks?|address(?:es)?|premises|corners?|intersections?)\b|"
     r"\bwhere\s+(?:do|did|does)\s+(?:most\s+)?[\w\s]{3,30}\s+(?:happen|occur|take\s+place)\b"),
     "I can't break figures down by street, address or type of place", "I can show neighborhoods, precincts or boroughs."),
    ((r"\b(?:list|show(?:\s+me)?|give\s+me)\s+(?:me\s+)?(?:every|each|all(?:\s+of)?(?:\s+the)?|the\s+(?:latest|last|most\s+recent))\s+"
     r"(?:\d+\s+)?(?:individual\s+|single\s+)?(?:incidents?|reports?|cases?|records?)\b"),
     "I don't list individual records", "I can give counts by area or time."),
    ((r"\b(?:what|how)\b[^.?!]{0,40}\b(?:average|mean|median)\b|\bon\s+average\b|"
      r"\baverage\s+(?:number|count|daily|weekly|monthly|yearly|annual)\b|"
     r"\b(?:average|mean|median)\s+(?:\w+\s+){1,4}(?:per|an?|each|every|by)\b"),
     _MEANS, "I can give the totals."),
    ((r"\b(?:standard\s+deviations?|std\.?\s*dev\w*|variances?|percentiles?|quartiles?|deciles?|interquartile|(?:the|a)\s+range\s+(?:of|in|for|between)|correlat\w+|regression)\b"),
     "I can't work out a spread, a percentile or a correlation", "I can show the figure for each month or area."),
    ((r"\b(?:cumulative(?:ly)?|running\s+(?:total|sum|count)s?|rolling|moving\s+average|year[\s-]over[\s-]year\s+average)\b"),
     "I can't add a figure up from month to month", "I can show each month on its own, or the total."),
    ((r"\b(?:an?|one|the\s+(?:typical|usual|normal|average))\s+(?:(?:typical|usual|normal|given|single|average)\s+)?(?:day|night|week)\b(?!\s+(?:ago|before|after|earlier|later|of|with|by|in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)))|"
      r"\b(?:at|during)\s+(?:its|the|their)\s+peak\b|\bpeak\s+(?:day|week|time)s?\b|\btypical\s+(?:day|week|month|year)\b(?!.*\b(?:month\s+by\s+month|by\s+month|each\s+month)\b)"),
     "I can't give a figure for one day or a typical week", "I can show it by month, day of the week or hour, or the total."),
    ((r"\b(?:arrested|robbed|shot|assaulted|attacked|burgled|burglari[sz]ed|victimi[sz]ed|charged|hit|reported)\s+(?:again|twice|repeatedly|(?:more|less)\s+than\s+once|(?:multiple|several|many|two|three|\d+)\s+times|only\s+once)\b|"
      r"\bfirst[\s-]time\b|\brepeat(?:ed)?\s+(?:arrest|victim|offen[cd]|crime|robber|burglar)\w*|\b(?:by|of|against|from|involving)\s+the\s+same\s+(?:person|people|man|woman|suspect|victim|offender|perpetrator|group)\b|\brecidivis\w+"),
     "the data does not follow one person from record to record", "I can give the count of records."),
    ((r"\b(?:involving|by|against|with|of|between|among)\s+(?:more\s+than\s+|at\s+least\s+)?(?:one|two|three|four|five|\d+|multiple|several|a\s+group\s+of|groups?\s+of|many)\s+(?:people|persons?|suspects?|victims?|men|women|offenders?|perpetrators?|attackers?|kids|teens)\b"),
     "the data does not say how many people were involved", "I can give the count of records."),
    ((r"\b(?:low|lower|high|higher|middle)[\s-](?:income|rent|poverty|wealth)\b|\b(?:poor(?:er|est)?|rich(?:er|est)?|wealth(?:y|ier|iest)|affluent|gentrif\w+|deprived)\s+(?:\w+\s+)?(?:areas?|neighbou?rhoods?|parts?|precincts?|districts?|places?)\b|"
      r"\b(?:areas?|neighbou?rhoods?|precincts?|districts?|places?)\s+(?:with|where)\s+(?:\w+\s+)?(?:low|high|higher|lower|the\s+highest|the\s+lowest)\s+(?:\w+\s+)?(?:rents?|incomes?|poverty|wealth|unemployment)\b"),
     "I can't choose areas by income or rent", "I can give figures for areas you name."),
    ((r"\b(?:in\s+the\s+open|out\s+in\s+the\s+open|outdoors?|indoors?)\b"), "the data here does not say what kind of place it was", "I can give the figure without it, or subway only."),
    ((r"\b(?:reported|filed|made)\s+(?:online|late|by\s+phone|in\s+person|the\s+same\s+day|days?\s+later)\b|\bnothing\s+(?:was\s+)?(?:taken|stolen)\b|\b(?:cost|costing)\s+(?:the\s+)?(?:victims?|people|someone)\b|"
      r"(?<=ies\s)went\s+to\b|\b(?:robberies|burglaries|assaults|crimes|murders|thefts|arrests|cases|complaints|felonies)\s+(?:went\s+(?:to|un)|turned\s+|ended\s+up\b|led\s+to\b|resulted\s+in\b)"),
     "the data does not say how it was reported or how it ended", "I can give the figure without it."),
    (r"\b(?:correlat\w+|cause[ds]?|because|predict(?:s|ed)?\s+by|linked\s+to|due\s+to)\b",
     "the data can't show causes or links between things", "I can give the counts side by side."),
)]
# Breakdown words, and the plan field value each one means.
_BY = [*semantic._GRAIN, *semantic._AREA_DIM,
       (re.compile(r"\b(?:each|every)\s+borough\b(?!\s+(?:but|except|besides))", re.IGNORECASE), "borough"),
       (re.compile(r"\b(?:each|every)\s+precinct\b", re.IGNORECASE), "precinct"),
       (re.compile(r"\b(?:each|every)\s+neighbou?rhood\b", re.IGNORECASE), "neighborhood"),
       (re.compile(r"\b(?:each|every)\s+council\s+district\b", re.IGNORECASE), "council_district"),
       (re.compile(r"\b(?:which|what)\s+month\b", re.IGNORECASE), "month"),
       (re.compile(r"\b(?:which|what|each|every|per|by)\s+(?:day\s+of\s+the\s+week|weekday)s?\b", re.IGNORECASE), "day_of_week")]
_TOP_WORD = re.compile(r"\b(?:which|what|the|top)\s+(two|three|four|five|six|seven|eight|nine|ten|\d{1,2})\s+"
                       r"(?:\w+\s+){0,2}?(?:neighbou?rhoods?|precincts?|boroughs?|districts?|stations?|crimes?|types?|areas)\b", re.IGNORECASE)
_NUM = {w: i for i, w in enumerate(("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 2)}
_SINGLE = re.compile(r"\b(?:which|what)\s+(?:\w+\s+){0,2}?(?:neighbou?rhood|precinct|borough|district|station|month|year|hour)\s+"
                     r"(?:\w+\s+){0,2}?(?:had|has|saw|was|is|recorded|reported)\s+the\s+(?:most|highest|fewest|lowest|least)\b", re.IGNORECASE)


_HOLIDAY = (("christmas eve", "12-24"), ("christmas", "12-25"), ("halloween", "10-31"),
            ("new year's eve", "12-31"), ("new year", "01-01"))


def _one_day(found: str, text: str, day: str) -> bool:
    if re.search(r"day$|days$|week", found, re.IGNORECASE) and not re.search("holiday", found, re.IGNORECASE):
        return False
    low = text.lower().replace("’", "'")
    name = next(((n, d) for n, d in _HOLIDAY if n in low), None)
    return bool(name) and day[5:] == name[1]


_MEAN = r"(?:averages?|mean|typical)"
_AVERAGE = [(re.compile(rf"\b{_MEAN}\b[^.?!]{{0,60}}\b(?:per|an?|each|every)\s+{u}\b|\b(?:per|an?|each|every)\s+{u}\b"
                        rf"[^.?!]{{0,20}}\b{_MEAN}\b|\b(?:{adj})\s+{_MEAN}\b|\b{_MEAN}\s+(?:{adj}|{u})\b", re.IGNORECASE), u)
            for u, adj in (("month", "monthly"), ("year", "yearly|annual"))]
_PER_OTHER = re.compile(r"\b(?:per|an?|each|every|by)\s+(?:day|week|hour|quarter|precinct|borough|neighbou?rhood|district|"
                        r"station|capita|person|resident|100)|\b(?:dai|week|hour|quarter)ly\b", re.IGNORECASE)


def average_per(text: str) -> str | None:
    """"month" or "year" when the message asks for an average over months or over years only."""
    found = [u for rx, u in _AVERAGE if rx.search(text)]
    return found[0] if len(found) == 1 and not _PER_OTHER.search(text) else None


# ── age groups ──────────────────────────────────────────────────────────────────────────

_BANDS = {(0, 17): "<18", (18, 24): "18-24", (25, 44): "25-44", (45, 64): "45-64", (65, 200): "65+"}
_YEARS_OLD = r"(?:[\s-]*(?:years?|yrs?|a[nñ]os)(?:[\s-]*olds?|\s+of\s+age|\s+de\s+edad)?|[\s-]*y/?o)?"
_AGES = (
    (re.compile(r"\b(?:minors?|juveniles?|kids?|child(?:ren)?|menores\s+de\s+edad|ni[nñ][oa]s?)\b", re.IGNORECASE),
     lambda m: (0, 17)),
    (re.compile(r"\b(?:seniors?(?:\s+citizens?)?|elderly|older\s+(?:adults|people)|ancian[oa]s?|personas\s+mayores)\b", re.IGNORECASE), lambda m: (65, 200)),
    (re.compile(rf"\b(?:under|below|younger\s+than|less\s+than|menor(?:es)?\s+de|<)\s*(?:the\s+age\s+of\s+)?(\d{{1,2}})\b(?![,.]?\d){_YEARS_OLD}", re.IGNORECASE), lambda m: (0, int(m[1]) - 1)),
    (re.compile(rf"\b(?:over|above|older\s+than|more\s+than|mayor(?:es)?\s+de)\s+(?:the\s+age\s+of\s+)?(\d{{1,2}})\b(?![,.]?\d){_YEARS_OLD}", re.IGNORECASE),
     lambda m: (65 if m[1] in ("64", "65") else int(m[1]) + 1, 200)),
    (re.compile(rf"\b(\d{{1,2}})\s*(?:\+|(?:and|or)\s+(?:over|older|up|above)|o\s+m[aá]s){_YEARS_OLD}", re.IGNORECASE), lambda m: (int(m[1]), 200)),
    (re.compile(rf"\b(\d{{1,2}})\s+(?:and|or)\s+(?:under|younger|below){_YEARS_OLD}", re.IGNORECASE), lambda m: (0, int(m[1]))),
    (re.compile(rf"\b(?:between\s+|aged?s?\s+|from\s+|entre\s+|de\s+)?(?:the\s+ages\s+of\s+)?(\d{{1,2}})\s*(?:to|-|–|and|through|a|y)\s*(\d{{1,2}})\b(?!\s*(?:st|nd|rd|th|precinct|district|/|:)){_YEARS_OLD}", re.IGNORECASE),
     lambda m: (int(m[1]), int(m[2]))),
    (re.compile(r"\b(?:in\s+their\s+)(?:early\s+|mid\s+|late\s+)?(\d0|twenties|thirties|forties|fifties|sixties)['’]?s?\b", re.IGNORECASE), lambda m: (20, 29)),
    (re.compile(r"\b(?:aged?\s+(\d{1,2})|(\d{1,2})[\s-]+years?[\s-]+olds?)\b", re.IGNORECASE), lambda m: (int(m[1] or m[2]),) * 2),
    (re.compile(r"\badults?\b|\badult[oa]s\b", re.IGNORECASE), lambda m: (18, 200)),
)
_ABOUT_AGE = re.compile(r"\b(?:age[ds]?|ages|years?[\s-]olds?|y/?o|older|younger|people|persons?|victims?|suspects?|arrest\w*|men|women|teen\w*|a[nñ]os|personas|"
                        r"v[ií]ctimas?|sospechosos?|boys|girls|everyone|anyone|those|who)\b", re.IGNORECASE)


_TEENS = re.compile(r"\b(?:teens?|teenage(?:d|rs?)?|adolescents?|adolescentes?)\b", re.IGNORECASE)


def ages(text: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """((youngest, oldest), where) for every age limit the text names."""
    out: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for i, (rx, read) in enumerate(_AGES):
        for m in rx.finditer(text):
            if any(a < m.end() and m.start() < b for _, (a, b) in out):
                continue
            if i in (2, 3, 4, 5, 6) and (not _ABOUT_AGE.search(text) or re.search(r"[$#]\s*$|precincts?\s+$|districts?\s+$", text[:m.start()], re.IGNORECASE)):
                continue  # "between 40 and 44" beside precincts; "over 50" of what?
            lo, hi = read(m)
            if lo <= hi and hi != 0:
                out.append(((lo, hi), m.span()))
    if not out:  # 13 to 19: no group. "Teenagers, I mean under 18" names its own limit.
        out += [((13, 19), m.span()) for m in _TEENS.finditer(text)]
    return out


def age_group(text: str) -> tuple[str | None, bool]:
    """(the age group the text names, whether it names an age no group matches)."""
    found = {a for a, _ in ages(text)}
    if not found:
        return None, False
    bands = {_BANDS.get(a) for a in found}
    return (bands.pop(), False) if len(bands) == 1 and None not in bands else (None, True)


NO_BAND = ("the age groups recorded are under 18, 18 to 24, 25 to 44, 45 to 64, and 65 and over", "I can show the figure for each age group.")


# ── the checks ──────────────────────────────────────────────────────────────────────────


@dataclass
class Declined:
    """One limit of the question that no query here applies."""

    kind: str  # what it is about, so that a later limit of the same kind replaces it
    what: str
    offer: str
    ambiguous: bool = False
    yes: bool = True  # the figure without it can be given
    phrase: str = ""  # the visitor's own words, for code to look at: never shown and never stored


# What a phrase is pointed out by: words of ours that stand next to it in the question.
_LANDMARKS = re.compile(rf"\b(?:{'|'.join(b for b in ('Manhattan', 'the Bronx', 'Bronx', 'Brooklyn', 'Queens', 'Staten Island'))}|(?:19|20)\d\d)\b", re.IGNORECASE)


def _plain(words: str) -> bool:
    """Only words this service knows itself: nothing a visitor made up is in them."""
    if len(words.split()) > 6:
        return False
    left = accounting._LAW.sub(" ", accounting._TYPES.sub(" ", accounting.NOUN.sub(" ", _LANDMARKS.sub(" ", words))))
    return all(w.lower() in accounting.PUBLIC_WORDS for w in re.findall(r"[^\W_]+(?:['’][^\W_]+)*", left)) and not re.search(r"[^\w\s'’,.-]", words)


def pointed(message: str, phrase: str) -> str:
    """How a reply refers to words it can't apply. They are quoted only when every one is a word on
    our own list; otherwise by where they stand, next to a word that is. What a visitor typed is
    never repeated for being in the question: it can be an instruction, a secret or a name."""
    if _plain(phrase):
        return f'"{phrase}"'
    at = message.lower().find(phrase.lower())
    if at >= 0:
        ours = [m for rx in (accounting._TYPES, accounting.NOUN, _LANDMARKS) for m in rx.finditer(message) if m[0].strip() and _plain(m[0])]
        before = max((m for m in ours if m.end() <= at), key=lambda m: m.end(), default=None)
        if before:
            return f'the words after "{before[0].strip()}"'
        after = min((m for m in ours if m.start() >= at + len(phrase)), key=lambda m: m.start(), default=None)
        if after:
            return f'the words before "{after[0].strip()}"'
    return "part of your question"


def _en_espanol(said: str) -> str:
    return said.replace("the words after", "las palabras después de").replace("the words before", "las palabras antes de").replace(
        "part of your question", "una parte de su pregunta")


def reply(declined: list[Declined], message: str, again: bool = False) -> str:
    """The limits that could not be applied, by name, and what can be given instead."""
    first = declined[0]
    es = scope.spanish(message)
    if not first.offer:  # a question of its own, asked before and still open
        return first.what
    if es:
        named = [d.what.removeprefix("I have no filter for ") for d in declined if d.ambiguous]
        what = f" No tengo un filtro para {_en_espanol(named[0])}." if named else ""
        return Unsupported([first.what], first.offer).reply_es + what
    unknown = list(dict.fromkeys(d.what.removeprefix("I have no filter for ") for d in declined if d.ambiguous))
    whats = [d.what for d in declined if d.offer and not d.ambiguous]
    if unknown:
        whats.append("I have no filter for " + (unknown[0] if len(unknown) == 1 else ", ".join(unknown[:-1]) + " or " + unknown[-1]))
    said = Unsupported(list(dict.fromkeys(whats)), first.offer).reply
    return ("The limit from your earlier question still applies. " if again else "") + said + (
        ' Say "without that" for the figure without this limit.' if again else "")


_YES = r"(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please|go\s+ahead|do\s+(?:that|it|so)|that(?:['’]s|\s+is|\s+would\s+be)?\s+(?:fine|ok(?:ay)?|good|great|works?|help(?:s|ful)?)|fine|s[ií]|claro|vale|dale|de\s+acuerdo|por\s+favor|" \
       r"(?:i\s+would|i['’]d\s+like\s+that)|(?:show|give)\s+(?:me\s+)?(?:that|it)|thanks?|gracias|instead)"
_ACCEPT = re.compile(rf"^\W*{_YES}(?:\W+{_YES})*\W*$", re.IGNORECASE)
_REMOVE = re.compile(r"\b(?:without|drop|ignor(?:e|ing)|remove|forget|skip|never\s?mind|leave\s+(?:out|off)|sin|quit[ae]|olvid[ae])\s+(?:about\s+)?(?:the\s+|el\s+|la\s+|esa?\s+|that\s+|this\s+|those\s+|these\s+)?"
                     r"(?P<o>it|that|this|them|those|eso|esto|(?:[\w'’-]+\s*){1,5})|\b(?:for\s+)?(?:any|all)\s+(?:times?|hours|day|days|of\s+(?:them|it)|locations?|places)\b|\bregardless\b", re.IGNORECASE)


# "everything, not just knives", "any weapon is fine", "no knife then", "all robberies"
_WIDEN = re.compile(r"\b(?:everything|all\s+of\s+them|every\s+one)\b(?:\W+not\s+(?:just|only)\s+(?:the\s+)?\w+)?|\bnot\s+(?:just|only)\s+(?:the\s+|with\s+|by\s+|a\s+)*(?P<what>[\w'’-]+(?:\s+[\w'’-]+){0,1})|"
                    r"\bany\s+(?:kind\s+of\s+)?(?:weapon|time|day|kind|type|weather)s?\b(?:\s+(?:is|are)\s+(?:fine|ok(?:ay)?|good))?|"
                    r"^\W*(?:ok(?:ay)?\W+)?no\s+(?P<no>[\w'’-]+)(?:\s+then)?\W*$|^\W*(?:ok(?:ay)?\W+)?(?:just\s+)?all\s+(?:the\s+)?[a-z]+\W*$", re.IGNORECASE)


def accepts_only(message: str) -> bool:
    return bool(_ACCEPT.match(message))


def removes(message: str, declined: list[Declined]) -> bool:
    """"Without that", "forget the night part": the open limit is taken back."""
    if w := _WIDEN.search(message):
        said = w["what"] or w["no"]
        return not said or any(_about(said, d) for d in declined)
    m = _REMOVE.search(message)
    if not m:
        return False
    if not m["o"] or re.match(r"(?:it|that|this|them|those|eso|esto)\b|.*\b(?:limit|filter|part|condition|restriction|l[ií]mite|filtro)\b", m["o"].strip(), re.IGNORECASE):
        return True
    return any(_about(m["o"], d) for d in declined)


_ABOUT = {_GUN: r"kni(?:fe|ves)|guns?|weapons?|armed|pistols?|firearms?", _TIME: r"times?|nights?|hours?|mornings?|evenings?|afternoons?|dark|late", _DAYS: r"days?|week\w*|holidays?|weather|rain\w*|snow\w*",
          _DEAD: r"fatal\w*|kill\w*|death\w*|injur\w*|dead"}


def _about(words: str, d: Declined) -> bool:
    """Do the words a person takes back name this limit?"""
    if d.kind in _ABOUT and re.search(rf"\b(?:{_ABOUT[d.kind]})\b", words, re.IGNORECASE):
        return True
    return bool(set(re.findall(r"[^\W\d_]{4,}", words.lower())) & set(re.findall(r"[^\W\d_]{4,}", d.what.lower())))


def _taken_back(message: str, declined: list[Declined]) -> list[Declined]:
    """The limits "forget the knife" takes back: that one only. "Without that" takes back all."""
    w, m = _WIDEN.search(message), _REMOVE.search(message)
    if w and (said := w["what"] or w["no"]):
        return [d for d in declined if _about(said, d)]
    if not m or not m["o"]:
        return list(declined)
    named = [d for d in declined if _about(m["o"], d)]
    return named or list(declined)


def accepts(message: str, declined: list[Declined], alternative: bool) -> bool:
    if alternative:
        return accepts_only(message)
    if not declined or not all(d.yes for d in declined):
        return False
    return accepts_only(message) or (removes(message, declined) and len(message.split()) <= 7 and len(_taken_back(message, declined)) == len(declined))


def still_open(declined: list[dict], message: str) -> list[Declined]:
    """The earlier limits this message neither removes nor makes unnecessary."""
    got = [Declined(**d) for d in declined]
    if accepts_only(message):
        return []  # "OK" on its own takes the offer; "OK, and in Queens?" keeps the limit
    if removes(message, got):
        gone = _taken_back(message, got)
        return [d for d in got if d not in gone]
    rows = {_TIME: r"\b(?:by|each|per|which|what)\s+hour\b", _DAYS: r"\b(?:by|each|per|which|what)\s+(?:day\s+of\s+the\s+week|weekday)\b",
            _MEANS: r"\btotals?\b", "age": r"\bby\s+age\b"}
    return [d for d in got if not (d.kind in rows and re.search(rows[d.kind], message, re.IGNORECASE))]


def without_note(declined: list[Declined]) -> str:
    words = [d.what.split('"')[1] for d in declined if d.what.count('"') > 1]
    named = f" ({' and '.join(words)})" if words else ""
    return f"This is the figure without the limit that could not be applied{named}; it covers more than the part you first asked about."


NOT_IN_FILTERS = "Your earlier message also asked for something the filters do not hold"
NOT_AS_WRITTEN = "Your earlier message was not applied as written. This answer uses only the filters shown with it."


def filters_note(declined: list[Declined]) -> str:
    """Said under an answer reached through the filters after a question back: what it leaves out."""
    if not any(d.offer for d in declined):
        return NOT_AS_WRITTEN  # a question of ours, which the filters may have settled
    words = list(dict.fromkeys(d.what.split('"')[1] for d in declined if d.offer and d.what.count('"') > 1))
    named = f" ({' and '.join(words)})" if words else ""
    return f"{NOT_IN_FILTERS}{named}. It is not part of this answer."


def names_subject(message: str) -> bool:
    """The message says what to count, so it can stand alone."""
    return bool(accounting.NOUN.search(message) or semantic.crime_types_in(message))


_ONE = re.compile(r"\b(?:which|what|where)\s+(?:\w+\s+){0,3}?(?:neighbou?rhood|precinct|borough|district)\b(?!s)|\btop\s+1\b|\bnumber\s+one\b|"
                  r"\bthe\s+(?:\w+\s+){0,2}?(?:neighbou?rhood|precinct|borough|district)\s+with\b", re.IGNORECASE)


def asks_one(message: str) -> bool:
    return bool(_ONE.search(message))


_DATE_WORDS = re.compile(r"(?:\W*\b(?:exclud(?:e|es|ing)|except(?:ing)?|for|without|not|but|other|than|besides|the|month|of|and|in|years?|"
                         + "|".join([*dates._NAMES, *dates._SHORT]) + r"|(?:19|20)\d\d)\b)+\W*", re.IGNORECASE)
PLACE_NAME = re.compile(r"^[\w\s.,'’&#/()-]+$")
_NUMBERED = re.compile(r"^\s*\d+[\w-]*\s+(?!(?:st|street|ave|avenue)\b)\w", re.IGNORECASE)
_STREET = re.compile(r"\b(?:street|st|avenue|ave|boulevard|blvd|road|rd|parkway|pkwy|expressway|broadway|highway|drive|lane|calle|avenida)\b\.?", re.IGNORECASE)


def no_such_place(name: str | None, typed: str, spot: dict | None, es: bool) -> tuple[str, dict | None]:
    """(the refusal for a street, address or building, the neighborhood offered instead). A whole
    street runs through several neighborhoods, so none is offered for it."""
    typed = re.sub(r"\s+", " ", typed).strip()
    address = bool(_NUMBERED.match(typed) and len(typed.split()) > 2)
    whole_street = bool(_STREET.search(typed)) and not address
    # `name` is the official label, once the place was found; the words as typed are not repeated.
    name = name or (("esa calle" if es else "that street") if whole_street else ("esa dirección" if es else "that address") if address
                    else ("ese lugar" if es else "that place"))
    said = (f"No tengo una cifra para {name}: los datos llegan hasta barrios y comisarías, no hasta una calle, una dirección o un edificio." if es else
            f"I can't give a figure for {name}: the data goes down to neighborhoods and police precincts, not to a street, an address or a building.")
    if whole_street or not spot:
        return said + (" Como alternativa más amplia, puedo contar un barrio o una comisaría si me dice cuál." if es else
                       " As a wider alternative, I can count a whole neighborhood or precinct if you name one."), None
    area = spot["primary"]["name"]
    place = {k: v for k, v in spot.items() if k != "point"} | {"mentioned": area}
    note = (f"Es la cifra de todo el barrio {area}, una zona más amplia que {name}; no hay cifra solo para {name}." if es else
            f"This is the figure for the whole {area} neighborhood, a wider area than {name}; there is no figure for {name} alone.")
    return said + (f" Como alternativa más amplia, puedo contar todo el barrio {area}, donde está. ¿Quiere esa cifra?" if es else
                   f" As a wider alternative, I can count the whole {area} neighborhood, which it is in. Would you like that instead?"), {"place": place, "note": note}


# ── one kind of record at a time ────────────────────────────────────────────────────────

_VICTIMS = re.compile(r"\b(?:victims?|v[ií]ctimas?)\b", re.IGNORECASE)
_REPORTS = re.compile(r"\b(?:complaints?|denuncias?|(?:reported|recorded)\s+(?!arrest)\w+)\b", re.IGNORECASE)
_BESIDE = re.compile(r"\b(?:and|versus|vs\.?|than|against|compared?|to|exceed\w*|outnumber\w*|y)\b", re.IGNORECASE)
_BOTH_ROLES = re.compile(r"\b(?:victims?\b[^.?!]{0,30}\b(?:and|or|vs\.?|versus|than|to|with)\s+(?:\w+\s+)?suspects?|suspects?\b[^.?!]{0,30}\b(?:and|or|vs\.?|versus|than|to|with)\s+(?:\w+\s+)?victims?)\b", re.IGNORECASE)


def records_mixed(plan: dict, message: str) -> str | None:
    """Two kinds of records in one question, where the plan counts one of them."""
    if plan.get("metric") == "arrests_per_100_complaints" or plan.get("requires_graph_relationships"):
        return None
    said = semantic.positive(message)
    arrested, victims = semantic.ARRESTED.search(said), _VICTIMS.search(said)
    if plan.get("dataset") == "shootings" and semantic.ARRESTED.search(said):
        return "the arrest records do not say which arrests were for a shooting"
    if plan.get("dataset") == "demographics" and (both := _BOTH_ROLES.search(said)) and "race" not in both[0]:
        return "I count victims or suspects, one at a time"
    if arrested and victims:
        return "the data does not link an arrest to a victim, and I count one kind of record at a time"
    reports = _REPORTS.search(said)
    if arrested and reports and plan.get("dataset") in ("arrests", "complaints", None):
        a, b = sorted((arrested.span(), reports.span()))
        if a[1] <= b[0] and _BESIDE.search(said[a[1]:b[0]]):
            return "I count one kind of record at a time, arrests or reported complaints"
    return None


def unsupported(plan: dict, message: str, claims: list[dict] | None = None) -> list[Declined]:
    """Every limit in the user's words that the plan does not hold: the ones known to have no field,
    and the unknown words that stand where a limit stands (accounting.py)."""
    text = message
    dims, types = set(plan.get("dimensions") or []), set(plan.get("crime_types") or [])
    out: list[Declined] = []
    taken: list[tuple[int, int]] = []
    left_out = semantic.left_out(text)

    def blank(rx: str, by: str = " ") -> None:
        nonlocal text
        text = re.sub(rx, lambda m: by * len(m[0]), text, flags=re.IGNORECASE)

    dates_at = _date_spans(message)
    if plan.get("completed") is not None:  # "attempted and not completed" is one limit
        same = [x for x in left_out if re.fullmatch(r"\W*(?:completed|attempted)\W*", x[1], re.IGNORECASE)]
        left_out = [x for x in left_out if x not in same]
        taken += [x[0] for x in same]
    if left_out and not plan.get("types_left_out"):
        for (a, b), what in left_out:
            if any(x < b and a < y for x, y in dates_at) or _DATE_WORDS.fullmatch(what):
                taken.append((a, b))
                continue  # read with the dates
            if (kind := _RECORD_KIND.fullmatch(what.strip())) and re.match(r"\W*(?:but\s+)?not\b", message[a:b], re.IGNORECASE) and plan.get("dataset") != ("arrests" if kind["a"] else "complaints" if kind["c"] else "shootings"):
                taken.append((a, b))  # "complaints, not arrests": which records to count, and those are counted
                continue
            if re.search(r"\barrests?\b", what, re.IGNORECASE) and plan.get("dataset") in (None, "complaints"):
                out.append(Declined("arrest link", "the data does not link a complaint to an arrest",
                                    "I can give arrests per 100 complaints."))
                taken.append((a, b))
                continue
            out.append(Declined("left out", f"I can't leave {pointed(message, what.strip())} out of a figure", "I can give the full figure, or that part on its own."))
            taken.append((a, b))
    if plan.get("dataset") == "arrests":
        taken += [m.span() for m in _NOT_REPORTS.finditer(message)]
        if m := _DONE_TO.search(message):
            out.append(Declined("arrest link", "the arrest records do not say who the crime was against", "I can give all arrests for it, or its recorded victims."))
    taken += [m.span() for m in scope._REST.finditer(message) if plan.get("cut_places") or len(plan.get("places") or []) > 1]
    if plan.get("types_left_out"):
        taken += [x[0] for x in left_out]
    if (m := re.search(r"\bminus\b", message, re.IGNORECASE)) and (a := semantic.crime_types_in(message[:m.start()])) and \
            (b := semantic.crime_types_in(message[m.end():])) and not set(a) & set(b):
        out.append(Declined("arithmetic", "I can't subtract one crime type from another", "I can give each figure on its own."))
    if (m := re.search(r"\b(?:serious|minor)\s+assaults?\b", message, re.IGNORECASE)) and len(types) > 1 and "crime_type" not in dims:
        out.append(Declined("severity", f'"{m[0]}" could mean more than one recorded type', "I can count felony assaults or misdemeanor assaults."))
    for a, b in taken:
        text = text[:a] + " " * (b - a) + text[b:]
    blank(r"average rate|dangerous weapons|weapons? (?:charges?|possession|offen[sc]es?|arrests?|crimes?)")
    if types == {"Dangerous Weapons"} or plan.get("dataset") == "shootings":
        blank(r"\b(?:guns?|weapons?|firearms?)\b")
    if types and types <= {"Murder", "Negligent Homicide"} and plan.get("dataset") in (None, "complaints"):
        blank(r"\b(?:killed|died|deaths?|dead|deadliest|muertos|murieron)\b")
    if (back := _REMOVE.search(text)) and back["o"] and not re.search(r"\bhow\s+many\b", back["o"], re.IGNORECASE) \
            and not (semantic.crime_types_in(message[:back.start()]) and not re.match(r"forget|never|olvid", back[0], re.IGNORECASE)
                     and not ((f := scope.find(message)).cut or f.swapped)):
        text = text[:back.start()] + " " * (back.end() - back.start()) + text[back.end():]  # "forget the knife" sets no limit
        taken.append(back.span())
    taken += [m.span() for m in _WIDEN.finditer(text)]
    text = _WIDEN.sub(lambda m: " " * len(m[0]), text)
    for a in scope.find(text).areas:  # "White Plains Road", "Bayside": a name never holds a limit
        text = text[:a.start] + " " * (a.end - a.start) + text[a.end:]
    age_spans = [w for _, w in ages(message)]
    shown = {_DAYS: "day_of_week", _TIME: "hour"}
    known: list[tuple[int, int]] = [*dates_at, *age_spans, *taken]
    known += [m.span() for rx in (*_KNOWN_WORDS, scope._BARE_NUMBER) for m in rx.finditer(message)]
    if age_group(message)[1] and "age_group" not in dims:
        out.append(Declined("age", *NO_BAND))
    for rx, what, offer in _NO_FIELD:
        for m in rx.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in [*age_spans, *(x for x in dates_at if not re.search("week|day", m[0], re.IGNORECASE))]):
                continue
            known.append(m.span())
            if plan.get("average_per") and what == _MEANS:
                continue  # over whole months or years, by code
            if plan.get("dataset") == "compstat" and re.search("week", m[0], re.IGNORECASE):
                continue  # its own period is the week
            if plan.get("time_start") and plan.get("time_start") == plan.get("time_end") and (
                    _one_day(m[0], message, plan["time_start"]) or re.fullmatch(_WEEKDAY, m[0], re.IGNORECASE)
                    and dates.names_day(message)):
                continue  # "on Christmas Day 2024", "Friday, March 7": one date, and the plan holds it
            if m[0].lower().startswith("where") and dims & set(semantic.AREA_DIMENSIONS):
                continue  # "where do most robberies happen": answered by area
            if what.startswith("I can't keep only") and semantic._MIN_RESIDENTS.match(message, m.start()):
                continue  # rate rankings leave out areas with few residents
            if what.startswith("I can't limit a figure to one race") and "race" in dims:
                continue
            if re.fullmatch(r"\bby\s+(?:day|date|week)|weekdays?", m[0], re.IGNORECASE) and _WEEKDAY_ROWS.search(message):
                continue
            if shown.get(what) in dims and not re.search(r"\bonly\b|" + _CLOCK, m[0], re.IGNORECASE) and re.search(
                    r"\b(?:compare|vs\.?|versus|than|or|by\s+hour|each\s+hour|(?:which|what)\s+(?:hour|time|day))\b", message, re.IGNORECASE):
                continue  # "are weekends worse than weekdays?" shown for each day of the week
            if not any(d.kind == what for d in out):
                out.append(Declined(what, what.format(pointed(message, m[0].strip())) if what == _NOT_SAID else what, offer))
    if plan.get("area_mode") == "within":  # "the Brooklyn side of Council District 37": the overlap is counted
        known += [m.span() for m in re.finditer(r"\bside\s+of\b", message, re.IGNORECASE)]
    if (mixed := records_mixed(plan, message)) and not any(d.kind == "arrest link" for d in out):
        out.append(Declined("arrest link", mixed, "I can give each count on its own."))
    known += meaning.explained(plan, message)
    if plan.get("refers_to_previous_result") and plan.get("dataset") in ("arrests", "demographics"):
        known += counted.spans(message)
    names = [*(plan.get("places") or []), *(plan.get("buildings") or []), *(plan.get("cut_places") or [])]
    got = accounting.account(message, known=known, names=[str(n) for n in names],
                             has_types=bool(types) or plan.get("dataset") in ("arrests", "shootings", "subway", "compstat"),
                             graph=bool(plan.get("requires_graph_relationships")), counted=meaning.counted(plan, message),
                             limits=meaning.restrictions(plan, message))
    for phrase in got.ambiguous:
        if _DATE_WORDS.fullmatch(phrase):
            continue  # "excluding December": periods.py ends the period before it, or asks
        out.append(Declined("words", f"I have no filter for {pointed(message, phrase)}", "I can give the figure without it.", ambiguous=True, phrase=phrase))
    if claims is not None and not out:
        for o in constraints.check(message, claims, got.toks, got.strict.__contains__, plan, semantic.crime_types_in(message),
                                   bool(re.search(r"\barrest(?:s|ed|ees?)?\b", re.sub(r"\bnot\s+(?:just|only)\s+(?:the\s+)?arrests\b", " ", semantic.positive(message), flags=re.IGNORECASE), re.IGNORECASE))):
            if _DATE_WORDS.fullmatch(o.phrase):
                continue
            out.append(Declined("words", f"I have no filter for {pointed(message, o.phrase)}", "I can give the figure without it.", ambiguous=True, phrase=o.phrase))
    return out


_RECORD_KIND = re.compile(r"(?:just\s+|only\s+)?(?:the\s+)?(?:(?P<a>arrests?)|(?P<c>complaints?|reports?)|(?P<s>shootings?))", re.IGNORECASE)
_NOT_REPORTS = re.compile(r"\b(?:not|rather\s+than|instead\s+of)\s+(?:just\s+|only\s+)?(?:the\s+)?(?:complaints?|reports?)\b", re.IGNORECASE)
# "arrested for robbing women": the person named is whom it was done to, never who was arrested
_DONE_TO = re.compile(r"\b(?:robbing|assaulting|attacking|killing|murdering|raping|harassing|kidnapping|mugging|shooting|(?:crimes?|robber(?:y|ies)|assaults?|offen[sc]es|murders?|rapes?)\s+(?:against|of|on))\s+"
                      r"(?:an?\s+|the\s+)?(?:\w+\s+)?(?:wom[ae]n|girls?|females?|m[ae]n|boys?|males?|children|kids?|teen\w*|minors?|seniors?|people\s+(?:over|under|aged))\b", re.IGNORECASE)
_KNOWN_WORDS = (re.compile(r"\b(?:dangerous\s+weapons?|weapons?\s+(?:charges?|possession|offen[sc]es?)|guns?\s+arrests?)\b", re.IGNORECASE),)
_WEEKDAY_ROWS = re.compile(r"\b(?:which|what|by|each|every|per)\s+weekdays?\b", re.IGNORECASE)


def _date_spans(message: str) -> list[tuple[int, int]]:
    today = resolve_today()
    return dates_in(message, today, today, today.year).at


def restore(plan: dict, message: str) -> dict:
    """The plan with filters and breakdowns the message names and the planner left out."""
    p = dict(plan)
    said = semantic.positive(scope.asked(message))  # "My kids go to school in Queens" is no age limit
    laws = {v for stem, v in semantic._LAW.items() if re.search(rf"\b{stem}(?!\w*\s+assault)", said, re.IGNORECASE)}
    dims = list(p.get("dimensions") or [])
    share = p.get("metric") == "share"
    if "law_category" not in dims:
        if len(laws) == 1 and not p.get("law_category"):
            p["law_category"] = next(iter(laws))
        elif len(laws) > 1 and not share:  # "felonies versus misdemeanors": a row for each
            p["law_category"] = None
            dims.append("law_category")
    words = {w.lower()[:7] for w in re.findall(r"\b(?:attempted|completed)\b", said, re.IGNORECASE)}
    if len(words) == 1 and p.get("completed") is None:
        p["completed"] = "complet" in next(iter(words))
    sexes = {"Female" if semantic._WOMEN.search(m[0]) else "Male" for m in semantic._SEX.finditer(said)}
    if len(sexes) == 1 and not p.get("sex") and "sex" not in dims:
        p["sex"] = sexes.pop()
    elif len(sexes) == 2 and not p.get("sex") and "sex" not in dims and not share:
        dims.append("sex")
    if p.get("dataset") == "demographics":
        roles = {w for w in ("suspect", "victim") if re.search(rf"\b{w}s?\b", said, re.IGNORECASE)}
        if len(roles) == 1:
            p["role"] = roles.pop()  # the words say whose profile it is, never a default
    band, _ = age_group(said)
    if band and "age_group" not in dims:
        p["age_group"] = band
    if not p.get("crime_types"):
        p["crime_types"] = semantic.categories_in(said)
    if _MAJOR_SEVEN.search(message) and p.get("dataset") in (None, "complaints", "arrests"):
        p["crime_types"], p["law_category"] = list(semantic.MAJOR_SEVEN), None
    if p.get("dataset") != "compstat" and not semantic.compares_periods(p):
        dims += [d for rx, d in _BY if rx.search(message) and d not in dims]
        if both := _BY_BOTH.search(message):  # "by month and borough"
            dims += [d for w in both.groups() if (d := _KIND_OF[re.sub(r"\W+", " ", w.lower()).replace("neighbour", "neighbor").split()[0]]) not in dims]
        if (kind := ranked_kind(message)) and kind not in dims and not share:
            dims.append(kind)
        kinds = list(dict.fromkeys(semantic.crime_types_in(said)))
        if len(p.get("crime_types") or []) > 1 and _EACH_TYPE.search(message) and len(kinds) > 1 and "crime_type" not in dims \
                and not semantic.assault_or_theft(kinds) and not share and len(dims) < 2:
            dims.append("crime_type")
    if semantic.compares_periods(p) and len(kinds := list(dict.fromkeys(semantic.crime_types_in(said)))) > 1 and not [d for d in dims if d != "year"] \
            and re.search(r"\b(?:than|vs\.?|versus|compare[ds]?|each|both|or)\b", said, re.IGNORECASE) and not semantic.assault_or_theft(kinds):
        dims.append("crime_type")  # "did robberies grow faster than burglaries": a row for each, never one sum
    p["dimensions"] = list(dict.fromkeys(dims))
    unit = average_per(message)
    if unit and set(dims) <= {unit} and p.get("metric") in (None, "count", "trend") and not semantic.compares_periods(p) \
            and p.get("dataset") in (None, "complaints", "arrests", "shootings"):
        p |= {"average_per": unit, "dimensions": [unit], "sort": None, "top_n": None}
    m = _TOP_WORD.search(message)
    if m and p["dimensions"] and not p.get("top_n"):
        n = m[1].lower()
        p["top_n"] = _NUM.get(n) or int(n)
    if (n := place_asked(message)) and p["dimensions"]:
        # "the second most": the list down to it, so the place asked for is the last row
        p["top_n"] = max(n, p.get("top_n") or 0)
    return p


_KIND_OF = {"month": "month", "year": "year", "hour": "hour", "borough": "borough", "precinct": "precinct", "neighborhood": "neighborhood",
            "council": "council_district", "district": "council_district", "crime": "crime_type", "type": "crime_type", "age": "age_group", "sex": "sex", "gender": "sex", "race": "race"}
_KIND_RX = r"(month|year|hour|borough|precinct|neighbou?rhood|(?:council\s+)?district|crime\s+type|type|age(?:\s+group)?|sex|gender|race)"
_BY_BOTH = re.compile(rf"\bby\s+{_KIND_RX}\s+and\s+(?:by\s+)?{_KIND_RX}\b", re.IGNORECASE)
_RANKED = re.compile(r"\b(?:(?:which|what|the|top|safest|worst|deadliest)\s+|dangerous\s+)(?:\w+\s+){0,3}?(neighbou?rhoods|precincts|boroughs|council\s+districts)\b|"
                     r"\bmost\s+(?:common|frequent|reported)\s+(crimes|offen[sc]es|crime\s+types|types\s+of\s+crimes?)\b", re.IGNORECASE)


def ranked_kind(message: str) -> str | None:
    """"Which council districts had the most", "the safest neighborhoods", "the three most common crimes":
    the rows asked for. None when the areas of that kind are named: then those are the rows."""
    m = _RANKED.search(message)
    if not m or not (semantic._HIGH.search(message) or semantic._LOW.search(message)):
        return None
    kind = "crime_type" if m[2] else _KIND_OF[m[1].lower().replace("neighbour", "neighbor").split()[0][:-1] if not m[1].lower().startswith("council") else "council"]
    f = scope.find(message)
    if any(k[0] == kind for a in f.areas for k in a.keys) or f.rest or scope.asks_borders(message):
        return None
    return kind


_EACH_TYPE = re.compile(r"\b(?:or|vs\.?|versus|compare[ds]?|than|ratio|difference|separately|each|respectively|how\s+many\s+more)\b", re.IGNORECASE)
_MAJOR_SEVEN = re.compile(r"\b(?:(?:seven|7)\s+major|major\s+(?:seven|7))\s+(?:felon(?:y|ies)|crimes?|offen[sc]es)\b|\bindex\s+crimes\b", re.IGNORECASE)
_NTHS = {w: n for n, ws in enumerate(("second 2nd", "third 3rd", "fourth 4th", "fifth 5th", "sixth 6th", "seventh 7th", "eighth 8th", "ninth 9th", "tenth 10th"), 2) for w in ws.split()}
_NTH = re.compile(rf"\b({'|'.join(_NTHS)})[\s-]+(?:most|fewest|highest|lowest|largest|worst|safest)\b", re.IGNORECASE)
# "was third for robberies", "came in second", "ranked 3rd"; never "the 3rd Precinct"
_NTH_PLACE = re.compile(rf"\b(?:is|was|were|came|comes|rank(?:s|ed)?|placed?|finish(?:es|ed)?)\s+(?:in\s+)?(?:the\s+)?({'|'.join(_NTHS)})\b(?!\s+(?:precinct|district|quarter|half|week|month|day|year|avenue|street|degree))|"
                        rf"\b({'|'.join(_NTHS)})\s+place\b", re.IGNORECASE)


def place_asked(message: str) -> int:
    """"Which precinct was third?", "the second most" -> 3, 2; 0 when no place in an order is asked for."""
    m = _NTH.search(message) or _NTH_PLACE.search(message)
    return _NTHS[next(g for g in m.groups() if g).lower()] if m else 0


_SEASONAL = re.compile(r"\b(?:months?\s+of\s+the\s+year|calendar\s+months?|time\s+of\s+(?:the\s+)?year|seasonal\w*|typical(?:ly)?|usually)\b", re.IGNORECASE)


def split_months(plan: dict, message: str, start: str, end: str) -> dict:
    """Rows by month over more than one year are months of a year, never the same month of
    several years added together (unless the question is about the calendar month itself)."""
    dims = list(plan.get("dimensions") or [])
    if "month" not in dims or "year" in dims or start[:4] == end[:4] or plan.get("average_per") or \
            semantic.compares_periods(plan) or _SEASONAL.search(message) or plan.get("dataset") in ("compstat", "subway"):
        return plan
    i = dims.index("month")
    return {**plan, "dimensions": [*dims[:i], "year", *dims[i:]]}
