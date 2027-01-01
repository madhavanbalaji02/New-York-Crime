"""Source-grounded accounting of a question's constraints.

The planner says which words of the question ask for what: each constraint carries the words it was read
from (`text`), a kind, and for words that set no limit the kind "aside". Nothing it says is taken on
trust:

1. The words must stand in the question. A constraint read from words nobody wrote is void, and a filter
   of the plan that only such a constraint supports is asked about.
2. Every word that carries meaning is placed by code or by the planner, never ignored: words of the
   question's frame ("how many", "were reported", "please"; a closed list) set no limit, the readers of
   areas, dates, crime types and the other fields explain their own words, and what is left is `open`.
3. A limit the planner calls unsupported is declined. A phrase it calls an aside is one only if the
   sentence agrees: the phrase does not stand where a limit stands (accounting.py's grammar, run on
   every word outside the frame, not on unknown words alone). One vote is never enough.
4. A phrase the planner ties to a field, in words the readers don't know, is confirmed with the user.

So a planner that omits, mislabels or invents can cause a question back, never a figure for something
wider than was asked. It also cannot widen what a plan may hold: fields, compiler and answers are the
same as without it."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import BaseModel, field_validator

Kind = Literal["dataset", "measure", "crime_type", "place", "excluded_place", "period", "person", "severity", "grouping", "comparison",
               "exclusion", "denominator", "ranking", "output", "unsupported", "ambiguous", "aside"]


# Names the form itself uses for a field or a part, and the kind each one is. Not a list of wordings: a reply that
# says "age" for a condition about people says what "person" says.
_NAMES = {"age": "person", "age_group": "person", "sex": "person", "race": "person", "role": "person",
          "crime": "crime_type", "crime_types": "crime_type", "places": "place", "cut": "excluded_place", "cut_places": "excluded_place",
          "time_start": "period", "time_end": "period", "rows": "grouping", "dimensions": "grouping", "time_grain": "grouping",
          "metric": "measure", "law_category": "severity", "completed": "severity", "top_n": "ranking", "sort": "ranking"}


class Constraint(BaseModel):
    text: str  # words copied from the question
    # Free text on the wire: a label outside the list used to lose the whole reply, for the visitor too.
    kind: str

    @field_validator("kind")
    @classmethod
    def _known(cls, v: str) -> str:
        """One of `Kind`. A label nobody knows is a condition nobody placed: asked about, never skipped."""
        v = v.strip().lower()
        return v if v in get_args(Kind) else _NAMES.get(v, "ambiguous")


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


# The frame of a question about counts. Closed on purpose: a word that is not here has to be explained.
# Left out although common: words that can say which crimes are meant or what is measured ("station",
# "zone", "long", "home", "police", "open", "recent", "major").
FRAME = _w("""
everywhere elsewhere anywhere nowhere itself themselves needed improved improve improving worsened worsen worsening faster slower quicker fast slow
i me my we us our you your they them it he she one ones who what which when where why how whether that this these those there here then thing things something anything everything
and or but so because if than as also too either both else however though although while until versus vs respectively etc not no about above according across again against all almost already always any around at away back
before after between by compared down during each even ever every exactly few for from in into just like more most much many of off on once only onto or other others otherwise out over overall own per
please quick quickly brief briefly maybe perhaps possibly probably really roughly approximately approx actually basically honestly simply still such thus to together under up upon very well with within without yet
hi hello hey thanks thank ok okay sorry yes sure welcome good morning afternoon evening greetings kindly pls plz thx btw fyi um uh hmm alright cool great awesome
show tell give gives list find get got getting pull look looking looked see know want wants wanted need needs help let let's lets count calculate compute provide display draw make plot chart charts graph table tables map answer ask asked asking wonder wondering
wondered curious say check confirm explain describe summarize summarise summary fetch put present trying try interested interest understand learn figure figures out bring grab mean means meant question questions talk talking tabulate determine identify retrieve analyze analyse gather exact
reported reporting report recorded record filed logged registered happened happen happening happens occurred occur occurring occurs took take taking place committed commit seen saw see made experienced experience documented tracked counted listed published noted came come
number numbers total totals totaled totalled count counts counting sum amount rate rates average averages median percentage percentages percent share proportion trend trends trended trending change changes changed changing difference differences differ increase increases increased
increasing decrease decreases decreased decreasing decline declines declined declining rise rises rose risen rising fall falls fell fallen falling go goes going went gone grow grew grown growing growth drop dropped drops climb climbed climbing jump jumped surge surged move moved
higher highest lower lowest high low greater greatest bigger biggest large larger largest small smaller smallest fewer fewest less least worst worse best better top bottom rank ranked ranking rankings common often frequent frequently extent stand stands compare compares comparing comparison
compared ratio relative similar same different equal double doubled half twice peak peaked busiest maximum minimum level levels breakdown break broken split group grouped sort sorted order ordered separate separately individually column columns row rows figure
year years yearly annual annually month months monthly day days daily hour hours hourly week weeks weekly time times period periods date dates calendar since ago now today currently current latest last past previous prior next first second third start end beginning whole full entire
city citywide borough boroughs precinct precincts neighborhood neighborhoods neighbourhood neighbourhoods district districts council area areas nyc york new ny data dataset statistics statistic stats information info database compstat nypd
crime crimes type types category categories kind kinds
zero one two three four five six seven eight nine ten eleven twelve hundred thousand million once did do does done is are was were be been being am has have had having can could will would should may might must
a an the some any its his her their few several couple lot lots bunch somebody someone anybody anyone
through throughout instead rather than combined altogether plus minus including include included includes excluding exclude excluded leaving aside remaining rest far use using fraction portion population residents
tally crunch lay log logged handle handled gotten idea situation update updates stack stacks numerically
""")
FRAME_ES = _w("""
a además ahora al algo alguna algunos algún alta altas alto altos ambos antes aproximadamente aquí así aumentado aumentar aumentaron aumento aumentó ayuda ayudar año años baja bajado bajar bajaron bajo bajó barrio barrios bien borough boroughs buenas buenos busco cada
cambiado cambiaron cambio cambió cantidad casi categoría ciudad cometidos cometieron comisaría comisarías como compara comparación comparado comparar comunes común con conocer cual cuales cuanta cuantas cuanto cuantos cuál cuáles cuándo cuánta cuántas cuánto cuántos cómo
dame dar datos de decir decirme del denunciado denunciados denunciaron diferencia diga dime disminuido disminuyeron disminuyó distrito distritos día días dónde e el ella ellos en entre era es esa ese eso esos esta estadísticas este esto estos está están favor fue fueron
gracias gráfica gráfico ha haber han hasta hay hizo hola hora horas hubo igual información informe juntos la las le lista lo los mayor mayores me media menor menos mes meses mi mientras mostrar mucha muchas mucho muchos muestra muy muéstrame más necesito no nos nueva
número números o ocurre ocurren ocurrieron ocurrió otra otro otros para parte pasado pasados pasaron pasó periodo pero por porcentaje primer primero promedio proporción puede pueden puedes que quiero quisiera qué registradas registrado registrados registraron registró
reportadas reportado reportados reportaron resumen saber se según ser si sido sobre son su subido subieron subió sucedieron sí tabla también tasa tasas tendencia tiene tienen tipo tipos toda todas todo todos total totales tuvieron tuvo un una uno unos usted ver vez y ya york
""")

# "How long did it take", "how old": the measure asked for is not a count, a rate or a rank.
_HOW = re.compile(r"\bhow\s+([a-z]+)\b", re.IGNORECASE)
_HOW_COUNTED = _w("many much often common frequent frequently bad safe unsafe dangerous high low big large small does do did is are was were has have had can could would will about come the violent prevalent likely widespread")
_WHY = re.compile(r"\b(?:why|how\s+come)\b(?!\s+not\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Open:
    """Words of the question nothing in the plan accounts for."""
    phrase: str
    why: str  # unsupported | unplaced | confirm | unsourced


def _norm(s: str) -> str:
    return re.sub(r"[^\w$%]+", " ", s.lower().replace("’", "'")).strip()


def locate(text: str, message: str) -> tuple[int, int] | None:
    """Where the quoted words stand in the question, whole words in order; None when they don't."""
    words = _norm(text).split()
    if not words:
        return None
    m = re.search(r"(?<!\w)" + r"[^\w$%]+".join(map(re.escape, words)) + r"(?!\w)", message.lower().replace("’", "'"))
    return m.span() if m else None


# Words that say no more than a field of the plan already holds.
_HELD = (
    (lambda p: bool(p.get("crime_types")) and set(p["crime_types"]) <= {"Murder", "Negligent Homicide"},
     re.compile(r"\b(?:killed|died|dead(?:ly|liest)?|deaths?|lost\s+(?:their|his|her)\s+li(?:fe|ves)|lives|muertos|murieron|asesinad[oa]s?)\b", re.IGNORECASE)),
    (lambda p: "age_group" in (p.get("dimensions") or []), re.compile(r"\b(?:how\s+old|ages?|old(?:er)?|young(?:er)?|edad(?:es)?)\b", re.IGNORECASE)),
    (lambda p: p.get("sex") or "sex" in (p.get("dimensions") or []), re.compile(r"\b(?:sexos?|g[eé]neros?)\b", re.IGNORECASE)),
    *((lambda p, t=t: t in (p.get("crime_types") or []), re.compile(rf"\b(?:{rx})\b", re.IGNORECASE)) for t, rx in {
        "Robbery": r"robos?|atracos?", "Burglary": r"robos?\s+(?:en|a|de)\s+(?:casas?|viviendas?|domicilios?)|allanamientos?", "Murder": r"asesinatos?|homicidios?",
        "Rape": r"violaci(?:[oó]n|ones)", "Felony Assault": r"agresi(?:[oó]n|ones)(?:\s+graves?)?", "Grand Larceny": r"hurtos?\s+mayor(?:es)?",
        "Petit Larceny": r"hurtos?(?:\s+menor(?:es)?)?"}.items()),  # the recorded names, in Spanish
    (lambda p: p.get("dataset") == "arrests", re.compile(r"\b(?:police|cops|officers|(?:taken|took)\s+(?:\w+\s+)?into\s+custody|made)\b", re.IGNORECASE)),
    (lambda p: p.get("area_mode") == "within", re.compile(r"\b(?:overlaps?|straddles?|covers?|spans?|side|part)\b", re.IGNORECASE)),
    (lambda p: bool(p.get("cut_places")), re.compile(r"\b(?:skip(?:ping|s)?|ignor(?:e|es|ing)|omit(?:s|ting)?|dropp?(?:ing)?)\b", re.IGNORECASE)),
    # rate rankings by neighborhood hold residential areas only, so leaving these out is already done
    (lambda p: p.get("metric") == "rate_per_100k" and "neighborhood" in (p.get("dimensions") or []),
     re.compile(r"\b(?:exclud(?:e|ing)|without|leav(?:e|ing)\s+out|omit(?:ting)?|except)\s+(?:(?:the\s+|and\s+|or\s+)*(?:parks?|cemeter(?:y|ies)|airports?|rikers(?:\s+island)?)\W+)+", re.IGNORECASE)),
    (lambda p: p.get("metric") == "rate_per_100k", re.compile(r"\b(?:how\s+bad|per[\s-]resident\s+basis|safe\w*|dangerous|risky)\b", re.IGNORECASE)),
)
_BAD = re.compile(r"\bhow\s+(?:bad|badly|different|well)\b", re.IGNORECASE)  # how much of it there was
_GREETED = re.compile(r"^\W*(?:hi|hello|hey|dear|good\s+(?:morning|afternoon|evening)|hola)\b[^.!?,;]{0,30}[.!?,;]", re.IGNORECASE)
# The rows asked for. A kind the plan lost is not made up for by one total.
_ROWS = {"year": r"years?", "month": r"months?", "hour": r"hours?", "borough": r"boroughs?", "precinct": r"precincts?", "neighborhood": r"neighbou?rhoods?",
         "council_district": r"(?:city\s+)?council\s+districts?", "crime_type": r"(?:crime|offen[sc]e)\s+types?|types?\s+of\s+(?:crimes?|offen[sc]es?)",
         "station": r"(?:(?:subway|police|train|fire)\s+)?stations?", "race": r"races?", "sex": r"sex|gender", "age_group": r"age(?:\s+groups?)?"}
_ASKED_ROWS = {k: re.compile(rf"\b(?:by|per|each|every|for\s+each|(?:which|what)\s+(?:\w+\s+){{0,2}}?)\s*(?:{v})\b(?!\s+(?:(?:is|was)\s+(?:th(?:at|is))|except|but|besides|other\s+than|excluding|without|minus)\b)", re.IGNORECASE) for k, v in _ROWS.items()}


def rows_missing(plan: dict, message: str) -> list[Open]:
    """Breakdowns the words ask for ("which precincts", "by station") that the plan does not have."""
    dims = set(plan.get("dimensions") or []) | {plan.get("time_grain")}
    if plan.get("dataset") == "subway" and plan.get("metric") == "per_million_riders" and plan.get("top_n"):
        dims.add("station")
    if plan.get("requires_graph_relationships"):
        dims |= {"precinct", "neighborhood"}  # one row for each area next to the one named
    if plan.get("cut_places"):
        dims |= {"borough", "precinct", "neighborhood", "council_district"}  # "every borough except Queens" is one total
    return [Open(m[0], "unplaced") for k, rx in _ASKED_ROWS.items() if k not in dims and (m := rx.search(message))]


def check(message: str, claims: list[dict], toks: list, material: Callable[[int], bool], plan: dict | None = None, named: list[str] | None = None,
          arrests: bool = False) -> list[Open]:
    """`toks`: the question's words with what the code's own readers made of them ("known", "noun", ...).
    `material(i)`: does word `i` stand where a limit stands, whatever word it is?"""
    placed = [(span, c["kind"]) for c in claims if (span := locate(c["text"], message))]
    out: list[Open] = []

    def over(i: int, *kinds: str) -> bool:
        return any(a <= toks[i].a < b and (not kinds or k in kinds) for (a, b), k in placed)

    for (a, b), kind in placed:
        if kind in ("unsupported", "ambiguous"):
            out.append(Open(message[a:b].strip(), "unsupported"))
    plan = plan or {}
    held = [m.span() for holds, rx in _HELD if holds(plan) for m in rx.finditer(message)]
    held += [m.span() for rx in (_BAD, _GREETED) for m in rx.finditer(message)]
    for m in _HOW.finditer(message):
        if m[1].lower() not in _HOW_COUNTED and not any(a <= m.start() < b for a, b in held):
            out.append(Open(m[0], "unsupported"))
    out += [Open(m[0], "unsupported") for m in _WHY.finditer(message)]
    out += [Open(t.text, "unplaced") for t, after in itertools.pairwise(toks)  # "new burglaries": not "New York"
            if t.text.lower() in ("new", "nuevos", "nuevas") and after.tag in ("noun", "known") and not re.match(r"york|year", after.text, re.IGNORECASE)]

    apart = asides(toks)
    left: list[tuple[int, str]] = []
    for i, t in enumerate(toks):
        if not weak(t) or over(i, "unsupported", "ambiguous") or any(a <= t.a < b for a, b in held):
            continue
        if material(i) or i not in apart:
            left.append((i, "confirm" if over(i) and not over(i, "aside") else "unplaced"))
        elif not over(i):
            left.append((i, "unplaced"))  # one vote only: the sentence says aside, the planner says nothing
        elif over(i) and not over(i, "aside", "output"):
            left.append((i, "confirm"))
    k = 0
    while k < len(left):  # words side by side are one phrase
        j = k
        while j + 1 < len(left) and left[j + 1][0] - left[j][0] <= 2 and left[j + 1][1] == left[k][1]:
            j += 1
        out.append(Open(message[toks[left[k][0]].a:toks[left[j][0]].b], left[k][1]))
        k = j + 1
    return list(dict.fromkeys(out + rows_missing(plan, message) + unused(plan, message, named or []) + unapplied(plan, message, toks, material, arrests)))


# A filter of the plan, the words that can ask for it, and what to call it. A filter with no such words
# is the planner's own: the figure would be for something narrower than, or other than, the question.
_FELONY = r"felon\w*|misdemeanou?rs?|violations?|infractions?|major|serious|minor|petty|severity|class\s+[a-e]|delitos?\s+(?:graves?|menores)"
_SOURCES = (
    ("sex", lambda v: v, r"wom[ae]n|females?|girls?|m[ae]n|males?|boys?|sex(?:es)?|genders?|ladies|lady|guys?|her|his|mujer(?:es)?|hombres?|niñ[oa]s?|sexo", "one sex"),
    ("age_group", lambda v: v, r"ages?|aged|years?[\s-]+old|old(?:er)?|young(?:er)?|under|over|between|minors?|teen\w*|kids?|child(?:ren)?|juveniles?|youths?|adults?|seniors?|elderly|\d+[\s-]*(?:to|-|–)[\s-]*\d+|edad(?:es)?|menores|jóvenes|años",
     "one age group"),
    ("law_category", lambda v: v, _FELONY, "one class of offense"),
    ("completed", lambda v: v is not None, r"attempt\w*|complet\w*|tried|tries|try|fail\w*|succe\w*|unsuccessful\w*|carried\s+out|intent\w*|consumad\w*", "attempted or completed crimes only"),
    ("subway_premises", lambda v: v, r"subways?|trains?|metro|transit|stations?|platforms?|underground|mta|rail\w*|riders?|ridership", "the subway only"),
    ("role", lambda v: v, (r"victims?|suspects?|perpetrators?|offenders?|who|whom|people|persons?|wom[ae]n|m[ae]n|girls?|boys?|males?|females?|race|sex|gender|ages?|aged|old|robbed|assaulted|attacked|killed|murdered|raped|hurt|"
     r"v[ií]ctimas?|sospechos\w*|personas?|mujer(?:es)?|hombres?|quien(?:es)?|blacks?|whites?|hispanics?|asians?|latin\w*"), "recorded victims or suspects"),
    ("dataset", lambda v: v == "arrests", r"arrest\w*|detenid\w*|detencion\w*|custody|collar\w*|booked|apprehend\w*|caught|clearance|locked\s+up|nabbed|busted|picked\s+up", "arrests"),
    ("dataset", lambda v: v == "shootings", r"shoot\w*|shot\w*|gun\w*|firearm\w*|tirote\w*|bale\w*|disparo\w*", "shootings"),
    ("dataset", lambda v: v == "subway", r"subways?|trains?|metro|transit|stations?|riders?|ridership|mta", "the subway only"),
    ("metric", lambda v: v == "rate_per_100k", r"rates?|per|(?:every|each)\s+(?:100|hundred)|100,?000|100k|capita|population|residents?|safe\w*|unsafe|danger\w*|risk\w*|adjust\w*|relative|compared\s+to\s+its\s+size|proportion\w*|tasas?|por\s+cada|habitantes?|segur\w*|peligros\w*|violent\s+(?:is|place)|bad|worst", "a rate per resident"),
    ("metric", lambda v: v == "arrests_per_100_complaints", r"arrest\w*|detenid\w*|solv\w*|clear\w*", "arrests per complaint"),
    ("metric", lambda v: v == "per_million_riders", r"rid(?:e|er|ers|ership)|per|passengers?|traffic|busy|busiest", "a rate per rider"),
)


def unsourced(plan: dict, message: str, before: dict | None = None) -> str | None:
    """What to ask when the plan holds a filter that no words of the question ask for. `before`: the plan
    of the conversation so far, whose filters were asked for then."""
    for key, holds, words, what in _SOURCES:
        v = plan.get(key)
        if v in (None, False, "", "none") and not (key == "completed" and v is False) or not holds(v) or (before or {}).get(key) == v:
            continue
        if key == "role" and plan.get("dataset") != "demographics":
            continue
        if not re.search(rf"\b(?:{words})\b", message, re.IGNORECASE):
            return f"Your question does not say to use {what}. Should I do that, or count all reported crimes that match the rest of it?"
    return None


_VIOLENT = re.compile(r"(?<!stolen )\b(?:non-?\s?)?(?:violent|violence|property|violent[oa]s?)\b", re.IGNORECASE)
_CLASS = re.compile(r"\b(?:felon(?:y|ies)|misdemeanou?rs?|violations?)\b(?!\s+(?:assaults?|rate))", re.IGNORECASE)


def unused(plan: dict, message: str, named: list[str]) -> list[Open]:
    """Words the readers know that the plan holds nothing for: a crime type that was named, "violent",
    "felony". `named`: the crime types read from the words. Knowing a word is not applying it."""
    types = set(plan.get("crime_types") or []) | set(plan.get("types_left_out") or [])
    if plan.get("dataset") not in (None, "complaints", "arrests", "demographics") or "crime_type" in (plan.get("dimensions") or []):
        return []
    out = []
    if types and (m := _VIOLENT.search(message)) and not types & {"Violent", "Property"}:
        out.append(Open(m[0], "unplaced"))
    if not plan.get("law_category") and "law_category" not in (plan.get("dimensions") or []) and (m := _CLASS.search(message)):
        out.append(Open(m[0], "unplaced"))
    if types and (missing := [t for t in named if t not in types]):
        out += [Open(f"{t.lower()}", "unplaced") for t in missing[:2]]
    return out


_WEAPON_CRIME = re.compile(r"\b(?:dangerous\s+weapons?|weapons?\s+(?:charges?|possession|offen[sc]es?|crimes?|complaints?))\b", re.IGNORECASE)
_COMPOUND = re.compile(r"\b(?!(?:year|month|week|day|hour|non|per)-)(?![a-z]+-(?:by|to|over|on|year|month)\b)[a-z]{2,}-[a-z]{2,}\b", re.IGNORECASE)


def unapplied(plan: dict, message: str, toks: list, material: Callable[[int], bool], arrests: bool) -> list[Open]:
    """Words the readers know, used in a way the plan does not hold: something left out ("did not
    involve a weapon"), an arrest in a question about complaints, a described noun ("small-time")."""
    out = []
    excludes = plan.get("cut_places") or plan.get("types_left_out") or plan.get("completed") is not None or plan.get("area_mode") == "within"
    if not excludes:
        for i, t in enumerate(toks):
            if t.tag == "not" and t.text.lower() not in ("but", "only", "just") and material(i) and (
                    j := next((j for j in range(i + 1, min(i + 6, len(toks))) if toks[j].tag in ("noun", "stop", "known")), None)) and toks[j].tag == "noun":
                out.append(Open(message[t.a:toks[j].b], "unplaced"))
    counted, gone = set(plan.get("crime_types") or []), set(plan.get("types_left_out") or [])
    if counted and "Dangerous Weapons" in gone and not counted & {"Dangerous Weapons", "Weapons"} and not _WEAPON_CRIME.search(message):
        out.append(Open("weapon", "unplaced"))  # leaving possession charges out of robberies leaves nothing out
    if arrests and plan.get("dataset") in (None, "complaints", "demographics") and plan.get("metric") != "arrests_per_100_complaints":
        out.append(Open("arrest", "unplaced"))
    for m in _COMPOUND.finditer(message):
        after = next((t for t in toks if t.a >= m.end()), None)
        if after is not None and after.tag == "noun" and not any(t.tag in ("known", "noun") and t.a < m.end() and m.start() < t.b for t in toks):
            out.append(Open(m[0], "unplaced"))
    return out


_PERSON = _w("i me my we us our you your myself i'm im we're i've i'd")
_BACK = _w("they them their these those ones one it its such leave leaves skip ignore drop omit exclude without")
_GOES_ON = _BACK | _w("only just but and or with if even also plus where when who which that y o pero sin solo")
# "I only care about bodegas": the asker's own sentence, and still a limit
_NARROWS = _w("only care cares mean focus focused focusing limit limited interested except want need looking solely strictly especially particularly")
_BREAK = frozenset(",;:.?!()-–")


def asides(toks: list) -> frozenset[int]:
    """The words the sentence itself sets apart from what is counted: a part of its own, between stops,
    that counts nothing; or the words up to the count that belong to the asker ("my boss wants",
    "for our zoning study"). Everything else in the part that counts is about what is counted."""
    out: set[int] = set()
    start = 0
    for end in range(len(toks) + 1):
        if end < len(toks) and not (toks[end].tag == "stop" or toks[end].text in _BREAK and toks[end].text != "-"):
            continue
        part = range(start, end)
        counts = [i for i in part if toks[i].tag in ("noun", "known", "not") and toks[i].text.lower() != "nobody"]
        said = [toks[i].text.lower().replace("’", "'") for i in part]
        purpose = len(said) > 2 and (said[0] in ("it's", "that's") or said[0] in ("it", "this", "that") and said[1] in ("is", "was")) and "for" in said[1:4]
        if not counts and not purpose and part and (said[0] in _GOES_ON or any(w in _BACK | _NARROWS and said[k + 1:k + 2] != ["to"] for k, w in enumerate(said))):
            pass  # ", but leave out phone snatchings", "They wore masks.": still about what is counted
        elif not counts:
            if len(part) > 3 or any(toks[i].text.lower() in _PERSON for i in part):
                out |= set(part)  # "I'm writing a zoology paper"; not ", basements" or ", at gunpoint"
        else:
            who = [i for i in part if toks[i].text.lower() in _PERSON]
            for i in who:
                j = i
                while j + 1 < end and toks[j + 1].tag not in ("noun", "known", "not", "stop"):
                    j += 1
                if j + 1 < end or i < counts[0]:  # the asker comes first, then what is counted
                    out |= set(range(i, j + 1)) if i < counts[0] else set()
                elif i > counts[-1]:
                    out |= set(range(i, end))  # "... in 2024 for my boss"
        start = end + 1
    return frozenset(out)


def weak(t) -> bool:
    """A word that is neither frame nor read by code."""
    low = t.text.lower().replace("’", "'")
    return t.tag in ("plain", "situated", "unknown") and bool(re.search(r"[^\W\d_]{2}", low)) and low not in FRAME and low not in FRAME_ES \
        and low.removesuffix("'s") not in FRAME and not low.endswith("n't")
