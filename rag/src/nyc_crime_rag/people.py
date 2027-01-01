"""Who a question counts: women, men, an age group, everybody, a row for each; victims, suspects or
people arrested. A follow-up that names one of these replaces what stood before: "by sex" after a
question about men is about everybody again. (Taken from the separate arrests fix, PR #56.)"""

from __future__ import annotations

import re

_ARRESTED = re.compile(r"\b(arrest(s|ed|ees?|ing)?|arrestos?|arrestad[oa]s?|detenid[oa]s?)\b", re.IGNORECASE)
_VICTIMS = re.compile(r"\b(victims?|v[ií]ctimas?)\b", re.IGNORECASE)
_SUSPECTS = re.compile(r"\b(suspects?|sospechos[oa]s?)\b", re.IGNORECASE)
_NOT_ARRESTED = re.compile(r"\b(not|never|n[o']t|without|no|nunca|sin)\s+(yet\s+|ever\s+|being\s+|been\s+|fueron\s+|han\s+sido\s+|ser\s+)*"
                           r"(arrested|arrestad[oa]s?|detenid[oa]s?)\b|n['’]t\s+(ever\s+|been\s+)*arrested\b", re.IGNORECASE)
# "suspects and arrests", "arrested or named": two kinds of records, not arrested suspects
_EITHER = re.compile(r"\b(suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?)\s+(and|or|vs\.?|versus|than|y|o)\s+(the\s+|los\s+|las\s+)?\w+", re.IGNORECASE)
_NAMED = re.compile(r"\b(suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?|named|recorded|listed|reported|identified)$", re.IGNORECASE)
ASK = {  # English, Spanish
    "link": ("Arrests are not linked to victims or to suspects named in complaints. Which should I count: people arrested, victims, or suspects?",
             "Los arrestos no están vinculados con víctimas ni con sospechosos de denuncias. ¿Qué cuento: personas arrestadas, víctimas o sospechosos?"),
    "suspects": ("Do you mean suspects who were arrested, or suspects named in complaints? They are separate records.",
                 "¿Se refiere a sospechosos arrestados o a sospechosos de las denuncias? Son registros distintos."),
    "exclude": ("Should I count only women, only men, or show both?", "¿Cuento solo mujeres, solo hombres, o muestro ambos?"),
    "groups": ("I can count one sex in one age group, but I can't add up two different groups. Which one should I count?",
               "Puedo contar un sexo en un grupo de edad, pero no sumar dos grupos distintos. ¿Cuál cuento?"),
    "ages": ("Ages are recorded in these groups: under 18, 18-24, 25-44, 45-64 and 65 or older. Which one should I use?",
             "Las edades se registran en estos grupos: menores de 18, 18-24, 25-44, 45-64 y 65 o más. ¿Cuál uso?"),
    "race": ("I can't count one race on its own. Should I break victims or suspects down by race instead?",
             "No puedo contar una sola raza. ¿Desgloso víctimas o sospechosos por raza?"),
}


def records_named(message: str) -> str | None:
    """The records about people that the words name: "arrests", "victim", "suspect", "link" (both
    named, and the data does not connect them) or None."""
    arrested, victims, suspects = (bool(rx.search(message)) for rx in (_ARRESTED, _VICTIMS, _SUSPECTS))
    if _NOT_ARRESTED.search(message) or arrested and victims:
        return "link"
    if arrested and suspects:
        apart = any(_NAMED.search(m[0]) for m in _EITHER.finditer(message))
        return "link" if apart or re.search(r"\b(complaints?|denuncias?)\b", message, re.IGNORECASE) else "arrests"
    if victims and suspects:
        return None
    return "arrests" if arrested else "victim" if victims else "suspect" if suspects else None


_WOMEN = r"(?:wom[ae]n|females?|girls?|mujer(?:es)?|femenin[oa]s?|ni[nñ]as)"
_MEN = r"(?:m[ae]n|males?|boys?|hombres?|varon(?:es)?|masculin[oa]s?)"
_SEXES = re.compile(rf"\b(?:(?P<w>{_WOMEN})|(?P<m>{_MEN}))\b", re.IGNORECASE)
_BY = r"(?:by|per|each|every|for\s+each|por|cada|which|what|qu[eé])\s+(?:the\s+)?"
_BY_SEX = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:sex(?:es|o)?|genders?|g[eé]nero)\b|\b(?:sex|gender)\s+(?:breakdown|split)\b", re.IGNORECASE)
_BY_AGE = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:ages?|edad(?:es)?)\b|\bage\s+(?:breakdown|split)\b|\bhow\s+old\b", re.IGNORECASE)
_BY_RACE = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:races?|ethnicity|raza)\b", re.IGNORECASE)
_ALSO = re.compile(r"\b(?:also|too|as\s+well|tambi[eé]n|adem[aá]s)\b", re.IGNORECASE)
_ONE_RACE = re.compile(r"\b(?:black|white|hispanic|latin[oa]s?|asian)\s+(?:people|persons?|wom[ae]n|m[ae]n|victims?|suspects?|arrestees)\b", re.IGNORECASE)
_NOT_JUST = re.compile(rf"\b(?:not|no)\s+(?:just|only|solo|s[oó]lo)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_INSTEAD = re.compile(rf"\b(?:instead\s+of|rather\s+than|en\s+vez\s+de|en\s+lugar\s+de)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_NOT_SEX = re.compile(rf"\b(?:not|no|non|except|excluding|exclude|without|besides|other\s+than|excepto|sin|menos)\s+(?:the\s+|las\s+|los\s+|counting\s+|including\s+)*(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_HARMED = re.compile(rf"\b(?:against|contra)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_ALL_SEXES = re.compile(r"\b(?:all|any|either|every)\s+(?:sex(?:es)?|genders?)\b|\bregardless\s+of\s+(?:sex|gender)\b|\b(?:ambos|todos\s+los)\s+sexos\b", re.IGNORECASE)
_ALL_AGES = re.compile(r"\b(?:all|any)\s+ages?(?:\s+groups?)?\b|\bregardless\s+of\s+age\b|\btodas\s+las\s+edades\b", re.IGNORECASE)
_PEOPLE = re.compile(r"\b(?<!those )(?<!these )(?<!same )(?:people|persons|everyone|everybody|anyone|personas|gente|todo\s+el\s+mundo)\b", re.IGNORECASE)
_AGES = (
    ("<18", r"(?:under|below|younger\s+than)\s+(?:the\s+age\s+of\s+)?18|<\s*18|minors|juveniles?|child(?:ren)?|kids|ni[nñ]os|menores(?:\s+de\s+(?:18|edad))?"),
    ("18-24", r"18\s*(?:-|–|to|and|through|a|y)\s*24"), ("25-44", r"25\s*(?:-|–|to|and|through|a|y)\s*44"),
    ("45-64", r"45\s*(?:-|–|to|and|through|a|y)\s*64"),
    ("65+", r"65\s*(?:\+|(?:and|or|y|o)\s+(?:over|older|above|up|m[aá]s|mayores))|(?:over|above)\s+65|mayores\s+de\s+65|m[aá]s\s+de\s+65|seniors|elderly"),
)
_AGE = [(band, re.compile(rf"(?<![\w-])(?:{rx})(?![\w-])", re.IGNORECASE)) for band, rx in _AGES]
_YOUNG = re.compile(r"\b(?:girls?|boys?|ni[nñ]as)\b", re.IGNORECASE)
_ADULT_SEX = re.compile(r"\b(?:wom[ae]n|females?|m[ae]n|males?|mujer(?:es)?|hombres?)\b", re.IGNORECASE)
_TWO_GROUPS = re.compile(rf"\b(?:{_WOMEN}|{_MEN})\s+(?:and|or|y|o)\s+(?:the\s+|los\s+)?(?:child(?:ren)?|kids|minors|ni[nñ]os|menores|seniors|the\s+elderly)\b|"
                         rf"\b(?:child(?:ren)?|kids|minors|ni[nñ]os|menores|seniors)\s+(?:and|or|y|o)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_OTHER_AGE = re.compile(r"\b(?:under|over|below|above|younger\s+than|older\s+than|aged?|ages|menores\s+de|mayores\s+de|de)\s+\d{1,2}\b(?!\s*(?:%|percent))|"
                        r"\b\d{1,2}\s*(?:-|to|a)\s*\d{1,2}\s*(?:years?|a[nñ]os)\b|\b(?:adults?|teen\w*|adultos?|adolescentes?)\b", re.IGNORECASE)
_FILLER = re.compile(r"\b(?:and|y|what|how|about|qu[eé]|tal|only|just|now|solo|s[oó]lo|solamente|ahora|both|ambos|the|los|las|el|la|de|of|for|in|en|para|by|por|"
                     r"not|no|people|persons?|personas|group|grupo|aged?|ages|years?|a[nñ]os?|old|or|o|instead|then|please|show|me|break|down|it|that|split|"
                     r"victims?|v[ií]ctimas?|suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?|were|was|compare|vs|versus|entre|among|(?:19|20)\d\d)\b|[^\w]+", re.IGNORECASE)


def demographics_asked(message: str) -> dict:
    """What a message says about who is counted. Keys only for what it names: `sex` and `age_group` (a
    value, or None for everybody), `by` (breakdowns), `ask` (a question back is needed)."""
    out: dict = {"by": [d for d, rx in (("sex", _BY_SEX), ("age_group", _BY_AGE), ("race", _BY_RACE)) if rx.search(message)]}
    text = _INSTEAD.sub(" ", message)
    if _NOT_JUST.search(text) or _ALL_SEXES.search(text):
        out["sex"] = None
    elif _NOT_SEX.search(text):
        out["ask"] = "exclude"
    else:
        named = {"Female" if m["w"] else "Male" for m in _SEXES.finditer(text)}
        if len(named) == 1:
            out["sex"] = named.pop()
        elif named:  # "both men and women": a row for each
            out["by"] = list(dict.fromkeys(["sex", *out["by"]]))
    bands = [band for band, rx in _AGE if rx.search(message)]
    if len(bands) == 1:
        out["age_group"] = bands[0]
    elif bands or _OTHER_AGE.search(message):
        out["ask"] = "ages"
    elif _ALL_AGES.search(message):
        out["age_group"] = None
    elif _YOUNG.search(text) and not _ADULT_SEX.search(text):
        out["age_group"] = "<18"
    if _TWO_GROUPS.search(message):
        out["ask"] = "groups"
    if _ONE_RACE.search(message):
        out["ask"] = "race"
    if _PEOPLE.search(message):  # "people under 18" after a question about women: everybody of that age
        out.setdefault("sex", None)
        out.setdefault("age_group", None)
    return out if len(out) > 1 or out["by"] else {}


def only_demographics(message: str) -> bool:
    """A message that says nothing but who to count ("By sex?", "¿Y hombres?") changes the question before it."""
    if not demographics_asked(message):
        return False
    rest = message
    for rx in (_BY_SEX, _BY_AGE, _BY_RACE, _ALL_SEXES, _ALL_AGES, *(rx for _, rx in _AGE), _SEXES, _PEOPLE, _FILLER):
        rest = rx.sub(" ", rest)
    return not rest.strip()


def change(merged: dict, message: str) -> list[str]:
    """Apply what a follow-up says about sex and age to the merged plan. A new value replaces the old
    one; rows by sex or age lift the old filter on it, unless the message itself keeps one."""
    said, changed = demographics_asked(message), []
    if said.get("ask") or not said:
        return changed
    dims = [d for d in merged.get("dimensions") or [] if d]
    for key in ("sex", "age_group"):
        if key in said:
            merged[key] = said[key]
            dims = [d for d in dims if d != key or key in said["by"]]
            changed.append(key)
        elif key in said["by"]:
            merged[key] = None
    if said["by"]:
        kept = dims if _ALSO.search(message) else [d for d in dims if d not in ("sex", "age_group", "race")]
        dims = list(dict.fromkeys([*kept, *said["by"]]))
        changed.append("dimensions")
    merged["dimensions"] = dims
    if not dims and merged.get("metric") == "ranking":
        merged |= {"metric": "count", "top_n": None, "sort": None}
    return changed


def unclear(previous: dict, message: str) -> bool:
    """"And suspects?" after people arrested: the ones arrested, or the ones named in complaints?"""
    return previous.get("dataset") == "arrests" and records_named(message) == "suspect" and \
        not re.search(r"\b(?:complaints?|named|denuncias?|nombrad[oa]s?)\b", message, re.IGNORECASE)


_OF_THEM = re.compile(r"\b(?:of\s+(?:them|these|those)|they|these\s+\w+|those\s+\w+|de\s+ell[oa]s|de\s+es[oa]s)\b", re.IGNORECASE)


def links(previous: dict, message: str) -> bool:
    """"Were any of them arrested?" after victims: the same people in other records, which nothing connects."""
    now = {"arrests": "arrests", "demographics": previous.get("role") or "victim", "complaints": "complaints"}.get(str(previous.get("dataset")))
    named = records_named(message)
    return bool(now and named and named != now and not (named == "suspect" and now == "arrests") and _OF_THEM.search(message))


def spans(message: str) -> list[tuple[int, int]]:
    """Words a follow-up is changed by (`change`): they are applied, so they are no unknown limit."""
    return [m.span() for rx in (_ALL_SEXES, _ALL_AGES, _PEOPLE, *(rx for _, rx in _AGE)) for m in rx.finditer(message)]


def question(previous: dict, message: str, spanish: bool) -> str | None:
    """What to ask when a follow-up names people in a way one figure cannot hold, or could mean two things."""
    kind = demographics_asked(message).get("ask")
    if links(previous, message):
        kind = "link"
    elif unclear(previous, message):
        kind = "suspects"  # people arrested, or people named in complaints?
    return ASK[kind][spanish] if kind else None
