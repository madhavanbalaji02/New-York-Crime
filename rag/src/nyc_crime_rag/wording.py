"""What a written answer may say at all, and whether its claims in words are true of the rows.

attribution.py looks for known wrong labels beside a right figure. A list of wrong labels never
ends ("convictions", "carjackings", "the evening rush"), so this module works the other way round:
the answer to a data question may use a closed reporting vocabulary and the words of its own
evidence (question, areas, crime types, limits, notes, result). Any other word is a claim the
result does not hold. Words that state a rank, a comparison, a length of time, a rate or a wider
area are then recomputed from the rows.
"""

from __future__ import annotations

import re

from nyc_crime_rag import accounting, scope, semantic
from nyc_crime_rag import claims as rules


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


_REPORTING = _w("""
a about above account accounted accounts according across actual actually add added additional after again against all almost along already also although altogether am among an and another answer answers any appear appears
approximately are area areas around as at available average averaged averages based be because been before being below between bit both borough boroughs breakdown broken but by calculated came can cannot categories category
census change changed changes chart city city's citywide city-wide clear close code column combined come comes compare compared comparing comparison complete complaint complaints complex computed contain contains council count counted counting counts
cover covered covering covers crime crimes current currently daily data database dataset date dates day days decline declined decrease decreased department difference different differences district districts do does doing done down drop dropped due during
each equal equals estimate estimates even every exact exactly except excludes excluded excluding fall fallen falls fell few fewer fewest figure figures filed final first followed following for from full gave give given gives go going greater greatest group groups grew
had has have here high higher highest hour hours how however i if in incident incidents include included includes including increase increased increases indicate instead into is it its itself just know known large larger largest later latest lead leading least led less like limited list listed little low lower lowest
made make makes many match matched matching may mean means measured measures meet met might month monthly months more most much name named namely near nearly need neighborhood neighborhoods neither next no none nor not note noted notes nothing now number numbers nyc nypd nypd's nypd’s
occur occurred occurring occurs of offense offenses offence offences official on once one ones only or order other others our out over overall own part people per percent percentage period periods place placed places please plus point points police population precinct precincts previous
provide provided publicly published question questions range ranged ranges rank ranked ranking ranks rate rates rather ratio recent record recorded records register registered relative remained report reported reports resident residents respectively result results rise risen rose round rounded roughly row rows runs
same saw second see seen separate separately share shared show showed showing shown shows single slight slightly small smaller smallest so some specific specifically stand stands states station stations still stood such sum summary table than that the their them then there these they third this those though three through throughout thus tied ties time times to together top total totaled totaling totalled totals two
type types under unchanged until up us use used uses using value values versus vs was we went were what when where whether which while who whole whose will with within without would year year's years year’s yes york you your zero
fourth fifth sixth seventh eighth ninth tenth four five six seven eight nine ten
thousand million hundred things ordered sorted capped measure measures personal risk say says why yet written could verified verify full-year single-year whether percent-change contrast slight margin close closely
steady flat remains remain stayed net gap apart least never confirmed several related details detail file information statistics address location locations adjusted returned query selected description classification must might shootings arrests victims victim subway across-the-board highest-ranking non exclude left missing half twice double doubled tripled halved peak peaked accounting made-up make-up respective behind-the-scenes
january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday
don't doesn't isn't aren't can't cannot didn't wasn't weren't won't i'm it's that's there's what's
st nd rd th s t am pm m p k noon midnight
""")
_SPANISH = _w("""
registró registro registraron registradas registrados reportadas reportados denuncias denuncia presentaron según también fueron había hubo respecto comparación aumento disminución disminuyó aumentó cayó subió bajó
robos robo residentes habitantes barrio distrito comisaría seguido seguida lugar puesto primero segundo tercero mayor menor número cifra cifras tuvo tuvieron cada datos policía nueva york enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
delitos delito incidentes incidente arrestos arresto detenciones personas tiroteos asesinatos asesinato homicidios homicidio asaltos asalto agresiones agresión hurtos hurto violaciones violación graves grave vehículos vehículo completo completa durante periodo período incluye incluyen cubre cubren total totales suma sumaron alcanzó son fue es un una dos tres cuatro cinco seis siete ocho nueve diez
""")
# In a sentence only when the question or the evidence says them too, whatever vocabulary holds.
_SCALE = (  # words for a size of change: (words, the later figure as a share of the earlier, at least, at most)
    (re.compile(r"\bdoubl(?:ed|ing)\b", re.IGNORECASE), 1.85, 2.15), (re.compile(r"\btripl(?:ed|ing)\b", re.IGNORECASE), 2.8, 3.2), (re.compile(r"\bhalved\b", re.IGNORECASE), 0.45, 0.55))
_EVERY = re.compile(r"\b(?:every|each|all|no|none)\b[^.;]*?\b(?P<w>more|fewer|less|above|below|over|under)\b(?:\s+than)?\s+(?P<n>\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_HELD_BACK = _w("half quarter since violent property noon midnight last")
_TOKEN = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_SKIP = re.compile(r"\bnew\s+york(?:\s+city)?\b|https?://\S+|`[^`]*`|\b[a-z]+(?:_[a-z0-9]+)+\b|\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
_UNIT = r"(?P<u>hour|day|week|month|quarter|year|night|hora|d[ií]a|semana|mes|a[nñ]o)"
_PER_UNIT = re.compile(rf"\b(?:per|each|every|an?|por|cada|al)\s+(?:single\s+)?{_UNIT}\b|\b(?P<ly>hourly|daily|weekly|monthly|quarterly|yearly|annual(?:ly)?|nightly)\b", re.IGNORECASE)
_LY = {"hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter", "yearly": "year", "annual": "year", "annually": "year", "nightly": "night"}
_ES = {"hora": "hour", "dia": "day", "día": "day", "semana": "week", "mes": "month", "año": "year", "ano": "year"}
_NEAR_TIME = re.compile(r"\b(?:last|this|past|previous|next|the\s+(?:prior|following))\s+(?:\w+\s+)?(?:year|month|quarter|week|summer|winter|spring|fall|autumn)\b|\bso\s+far\b|\byear\s+to\s+date\b", re.IGNORECASE)
_ORD = {w: n for n, ws in enumerate(("first 1st", "second 2nd", "third 3rd", "fourth 4th", "fifth 5th", "sixth 6th", "seventh 7th", "eighth 8th", "ninth 9th", "tenth 10th"), 1) for w in ws.split()}
_RANK = re.compile(rf"\b(?P<o>{'|'.join(_ORD)}|last)\b(?!\s+(?:precinct|district|half|quarter|day|month|year|week|row|time|\d))", re.IGNORECASE)
_THAN = re.compile(r"\b(?P<w>more|fewer|less|higher|lower|greater|larger|smaller|above|below)\b(?P<mid>[^.;]*?)\bthan\b", re.IGNORECASE)
_UP = _w("more higher greater larger above")
_ZERO = re.compile(r"\b(?:no|not\s+(?:\w+\s+)?any|zero|none\s+of\s+the)\s+(?:\w+\s+){0,3}?(?:complaints?|crimes?|arrests?|incidents?|shootings?|robberies|burglaries|murders?|assaults?|thefts?|larcenies|offen[sc]es|records?|cases)\b"
                   r"(?!\s+(?:data|types?|rates?))", re.IGNORECASE)
_ALL_CRIME = re.compile(r"\b(?:all|every|any|total|overall)\s+(?:\w+\s+){0,2}?(?:crimes?|offen[sc]es)\b(?!\s+(?:complaints?|reports?)\s+(?:of|for))|\bcrimes?\s+of\s+(?:all|every|any)\b", re.IGNORECASE)
_BARE_CRIME = re.compile(r"\b\d[\d,.]*\s+(?:\w+\s+){0,2}?(?:crimes?|offen[sc]es)\b", re.IGNORECASE)
_CITY = re.compile(r"\bcity-?\s?wide\b|\bacross\s+(?:the\s+)?(?:whole\s+|entire\s+)?(?:city|(?:all\s+)?five\s+boroughs|new\s+york\s+city|nyc)\b|\b(?:nyc|new\s+york\s+city|the\s+(?:whole\s+|entire\s+)?city)\s+(?:as\s+a\s+whole\s+)?(?:had|recorded|saw|reported|registered)\b", re.IGNORECASE)
_LISTED = re.compile(r"\b(?:these|those|top|listed|shown|combined|bottom|together|list|table)\b", re.IGNORECASE)
_WHOLE = re.compile(r"\b(?:of|all|total|totals|city-?wide|overall|whole|entire|de|todos|todas)\b", re.IGNORECASE)
_CLOCK = re.compile(r"\b(?P<h>\d{1,2})(?::00)?\s*(?P<ap>[ap])\.?\s?m\b", re.IGNORECASE)
_CRIME_PLURAL = r"(?:robberies|burglaries|murders|homicides|assaults|larcenies|thefts|rapes|crimes|complaints|offen[sc]es|felonies|misdemeanors|incidents)"


def _unit(m: re.Match) -> str:
    if m["ly"]:
        return _LY[m["ly"].lower()]
    return _ES.get(m["u"].lower(), m["u"].lower())


def _words_of(text: str) -> set[str]:
    return {w.lower().replace("’", "'") for w in _TOKEN.findall(text.replace("_", " "))}


def _type_words(types) -> set[str]:
    out: set[str] = set()
    for word, ts in semantic.CRIME_TYPE_WORDS.items():
        if ts and set(ts) <= set(types):
            out |= _words_of(word)
    return out


def _held(ev) -> set[str]:
    """The words of the evidence: what the question asked, what was counted, and its notes."""
    rows = " ".join(str(v) for r in ev.rows for v in r.values() if isinstance(v, str))
    types = [*ev.crime_types, *(v for r in ev.rows for k, v in r.items() if k in ("crime_type", "crime_category") and v)]
    texts = [scope.asked(ev.question), ev.period or "", rows, *map(str, ev.entities), *map(str, ev.caveats), " ".join(ev.columns), " ".join(map(str, types)),
             " ".join(map(str, scope.limit_words(ev.limits))) if ev.limits else "", str(ev.scope or ""), ev.data_version or "", str(ev.average or "")]
    return _words_of(" ".join(texts)) | _type_words(types)


def _known(word: str, held: set[str], spanish: bool = False) -> bool:
    w = word.lower().replace("’", "'")
    base = re.sub(r"'s$|'$", "", w)
    if spanish and (w in accounting._ORDINARY_ES or w in accounting._DET or w in accounting._AUX):
        return True
    for x in (w, base):
        if x in _HELD_BACK:
            return x in held
        if x in _REPORTING or x in _SPANISH or x in held:
            return True
    # another form of a word of the evidence: "robberies" of "robbery", "stolen" is not
    stem = re.sub(r"(?:ies|y|es|s|ed|e|ing)$", "", base)
    return len(stem) >= 4 and any(re.fullmatch(rf"{re.escape(stem)}(?:ies|y|es|s|ed|e|er|ers|ing)?", h) for h in held) \
        or "-" in base and all(_known(p, held, spanish) for p in base.split("-") if p)


def _metric(ev, table: rules.Table) -> str | None:
    """The one measure a sentence about order means."""
    order = re.findall(r"ORDER\s+BY\s+([\w\"]+)", ev.query or "", re.IGNORECASE)
    if order and order[-1].strip('"') in table.columns and table.kinds.get(order[-1].strip('"')) != "dimension":
        return order[-1].strip('"')
    cols = [c for c in table.columns if table.kinds.get(c) != "dimension" and c not in ("population", "ridership")]
    return cols[0] if len(cols) == 1 else next((c for c in cols if "per_" in c), cols[0] if cols else None)


def _names(text: str, table: rules.Table) -> tuple[str | None, list[tuple[int, int, str]]]:
    from nyc_crime_rag import attribution
    dims = [d for d in table.dims() if d not in ("year", "month", "hour")]
    if len(table.dims()) != 1 or not dims:
        return None, []
    said = attribution._mentions(text, attribution._labels(table, dims[0]))
    if dims[0] == "crime_type":
        for t in {str(r[dims[0]]) for r in table.rows}:
            for word in (w for w, ts in semantic.CRIME_TYPE_WORDS.items() if list(ts) == [t]):
                said += [(m.start(), m.end(), rules.norm(t)) for m in re.finditer(rf"\b{re.escape(word)}\w*", text, re.IGNORECASE)
                         if not any(a < m.end() and m.start() < b for a, b, _ in said)]
    return dims[0], sorted(said)


def _order_claims(sentence: str, ev, table: rules.Table, question: str) -> list[str]:
    out: list[str] = []
    dim, said = _names(sentence, table)
    col = _metric(ev, table)
    values = {rules.norm(r[dim]): r[col] for r in table.rows if r.get(dim) is not None and isinstance(r.get(col), int | float)} if dim and col else {}
    order = re.findall(r"ORDER\s+BY\s+[\w.\"]+\s+(ASC|DESC)\b", ev.query or "", re.IGNORECASE)
    up = bool(order) and order[-1].upper() == "ASC"
    low = bool(re.search(r"\b(?:fewest|lowest|smallest|least)\b", sentence, re.IGNORECASE))
    for m in _RANK.finditer(sentence):
        if m["o"].lower() == "last" and re.match(r"\s+(?:\w+\s+)?(?:years?|months?|weeks?|days?)\b", sentence[m.end():]):
            continue
        near = [x for x in said if x[1] <= m.start()][-1:] or [x for x in said if x[0] >= m.end()][:1]
        if not near or near[0][2] not in values:
            if table.rows and not re.search(rf"\b{m['o']}\b", question, re.IGNORECASE):
                out.append(f"says '{m[0]}', which the result does not show")
            continue
        mine, asc = values[near[0][2]], low if low or re.search(r"\b(?:most|highest|largest)\b", sentence, re.IGNORECASE) else up
        if up == asc and [rules.norm(r[dim]) for r in table.rows].index(near[0][2]) + 1 == _ORD.get(m["o"].lower()):
            continue  # its place in the list on the page
        ahead = sum(v < mine if asc else v > mine for v in values.values())
        if m["o"].lower() == "last":
            wrong = table.limited or table.truncated or mine != (max(values.values()) if asc else min(values.values()))
        else:
            ties = sum(v == mine for v in values.values())
            wrong = not ahead < _ORD[m["o"].lower()] <= ahead + ties or (table.limited or table.truncated) and asc != up
        if wrong:
            out.append(f"says '{m[0]}' of {near[0][2]}, which has another place in the result")
    for m in _THAN.finditer(sentence):
        if re.match(r"\s*(?:\$?\d|one\b|two\b|half\b|a\s+(?:quarter|third)\b)", sentence[m.end():]) or m["w"].lower() in ("more", "less") and re.match(r"\s*$", m["mid"]) and re.match(r"\s*\d", sentence[m.end():]):
            continue
        more = m["w"].lower() in _UP
        first, then = [x for x in said if m.start() < x[0] < m.end()][-1:] or [x for x in said if x[1] <= m.start()][-1:], [x for x in said if x[0] >= m.end()][:1]
        if first and then and first[0][2] in values and then[0][2] in values:
            a, b = values[first[0][2]], values[then[0][2]]
            if a == b or (a > b) != more:
                out.append(f"says {first[0][2]} has {m['w']} than {then[0][2]}, which the rows contradict")
        elif re.match(r"\s*(?:any|every|all|each)\b", sentence[m.end():]) and first and first[0][2] in values and not (table.limited or table.truncated):
            others = [v for k, v in values.items() if k != first[0][2]]
            if any((values[first[0][2]] > v) != more or values[first[0][2]] == v for v in others):
                out.append(f"says '{m['w']} than any other' of a row that is not")
        elif table.comparison and len(table.rows) == 1:
            row = table.rows[0]
            pair = [(row.get(f"earlier_{c}"), row.get(f"later_{c}")) for c in ("per_100k", "per_100k_residents", "complaints", "arrests", "shooting_incidents", "people_shot") if f"later_{c}" in row]
            years = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", sentence[m.end():])]
            later = rules.period_bounds(str(row.get("later_period") or ""))
            turned = bool(years and later and years[0] == later[1].year and later[0].year == later[1].year)
            if pair and all(isinstance(x, int | float) for x in pair[0]) and ((pair[0][1] > pair[0][0]) != (more != turned) or pair[0][0] == pair[0][1]):
                out.append(f"says {m['w']} than the other period, which the rows contradict")
        else:
            out.append(f"compares ('{m['w']} than') with something the result does not hold")
    if values and len(values) > 1 and (m := _EVERY.search(sentence)):
        n, high = float(m["n"].replace(",", "")), m["w"].lower() in ("more", "above", "over")
        hold = [v > n if high else v < n for v in values.values()]
        if any(hold) if m[0].lower().startswith("no") else not all(hold):
            out.append(f"says '{m[0]}', which is not true of every row")
    if table.comparison and len(table.rows) == 1:
        row = table.rows[0]
        ratios = [row[c] / row[e] for c in row if c.startswith("later_") and isinstance(row[c], int | float) and isinstance(row.get(e := c.replace("later_", "earlier_", 1)), int | float) and row[e]]
        for rx, low_end, top in _SCALE:
            if ratios and (m := rx.search(sentence)) and not any(low_end <= r <= top for r in ratios):
                out.append(f"says '{m[0]}', which the figures do not show")
        first_period = rules.period_bounds(str(row.get("earlier_period") or ""))
        second = rules.period_bounds(str(row.get("later_period") or ""))
        said_years = {int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", sentence)}
        if first_period and second and first_period[1].year != second[0].year and said_years == {first_period[0].year} and first_period[0].year == first_period[1].year \
                and re.search(r"%|\bpercent\b", sentence) and re.search(r"\b(?:fell|rose|dropped|declined|increased|decreased|down|up|changed|grew)\b", sentence, re.IGNORECASE):
            out.append(f"gives the change to {min(said_years)}, but it is the change after it")
    if (f := re.search(r"\bfollowed\s+by\b", sentence, re.IGNORECASE)) and values:
        first, then = [x for x in said if x[1] <= f.start()][-1:], [x for x in said if x[0] >= f.end()][:1]
        if first and then and first[0][2] in values and then[0][2] in values and values[first[0][2]] != values[then[0][2]] \
                and (values[first[0][2]] > values[then[0][2]]) == (low or up and not re.search(r"\b(?:most|highest|largest)\b", sentence, re.IGNORECASE)):
            out.append("lists the rows in another order than the result")
    return out


def _single(sentence: str, bound, table: rules.Table, ev, question: str) -> list[str]:
    """A superlative with nothing to compare with, or of a month or hour that is not the most."""
    from nyc_crime_rag import attribution
    high, low = attribution._HIGH.search(sentence) or re.search(r"\bthe\s+most\s+of\s+(?:any|all|the\s+(?:five|others?))\b", sentence, re.IGNORECASE) or re.search(r"\bpeak(?:ed)?\b", sentence, re.IGNORECASE), attribution._LOW.search(sentence)
    if bool(high) == bool(low) or table.comparison:
        return []
    word = high or low
    if attribution._NEGATED.search(sentence[:word.start()]):
        return []
    if len(table.rows) <= 1 and not table.limited and not table.truncated:
        return [] if word[0].lower().removeprefix("the ") in question.lower() else [f"says '{word[0].strip()}' with nothing to compare with"]
    dims, col = table.dims(), _metric(ev, table)
    if len(dims) == 1 and dims[0] in ("month", "hour", "year") and col and bound:
        values = [r[col] for r in table.rows if isinstance(r.get(col), int | float)]
        mine = [r.get(col) for _, _, cs in bound for c in cs for r in c.rows if str((c.claim.get("evidence") or {}).get("column")) == col]
        if mine and values and (max(values) if high else min(values)) not in mine:
            return [f"says '{word[0].strip()}' of a row that is not"]
    return []


def _figures(sentence: str, before: str, bound, table: rules.Table, ev) -> list[str]:
    """Each figure with the measure, year, crime type and total it stands for."""
    out: list[str] = []
    dims, many = table.dims(), {}
    for d in ("year", "crime_type"):
        many[d] = d in dims and len({r.get(d) for r in table.rows}) > 1
    limited_types = bool(ev.crime_types) and not any(t in semantic.CATEGORIES for t in ev.crime_types)
    ends = [n[0] for n in bound[1:]] + [len(sentence)]
    counted = ev.dataset if ev.query_language == "sql" else None
    blank, start = rules._blank_dates(sentence), 0
    first = bool(re.search(r"\b(?:19|20)\d\d\b", blank[:bound[0][0]]))
    for (pos, raw, cs), end in zip(bound, ends, strict=True):
        tail = sentence[pos + len(raw):end]
        beside = {int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", blank[start:pos] if first else blank[pos + len(raw):end])}
        start = pos + len(raw)
        if len(beside) == 1 and all(c.years for c in cs) and not any(c.years & beside for c in cs):
            out.append(f"{raw} is given to {min(beside)}, which is not its own period")
        cols = {str(ref.get("column")) if ref.get("query_id") != rules.SUMMARY_ID else str(ref.get("row_id")) for c in cs if (ref := c.claim.get("evidence") or {})}
        summed = [str(ref.get("column")) for c in cs if (ref := c.claim.get("evidence") or {}).get("query_id") == rules.SUMMARY_ID]
        rows = [r for c in cs for r in c.rows]
        head = sentence[:pos]
        if cols and all("per_" in c for c in cols) and re.match(rf"\s+(?:\w+\s+){{0,3}}?(?:arrests|shootings|{_CRIME_PLURAL})\b", tail, re.IGNORECASE) and not re.search(r"\bper\b|\brates?\b|\bpor\b|\btasas?\b", before + " " + sentence, re.IGNORECASE):
            out.append(f"{raw} is a rate, and the answer gives it as a count")
        if cols and not any("per_" in c or "rate" in c for c in cols) and re.search(r"^[^;,()]*\bper\s+(?:100,?000|100k|capita|resident|person|head|million|1,?000|100\b)", tail, re.IGNORECASE):
            out.append(f"{raw} is a count, and the answer gives it as a rate")
        if cols and all(c.startswith("all_") for c in cols) and not (_WHOLE.search(head[-45:]) or _WHOLE.search(tail[:60])):
            out.append(f"{raw} is the whole, and the answer gives it as the part")
        if re.match(r"[\d.,]+\s*%?\s*percentage\s+points?\b", sentence[pos:].lstrip("-\u2212"), re.IGNORECASE) and any("change" in c or "pct" in c for c in cols):
            out.append("gives a percent change as percentage points")
        if many["year"] and rows:
            mine = {int(r["year"]) for r in rows if str(r.get("year") or "").isdigit()}
            near = rules._years_near(rules._blank_dates(sentence), pos, (0, len(sentence))) or {int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", before)}
            if mine and (not near or not near & mine):
                out.append(f"{raw} is not given with the year of its row")
        if many["crime_type"] and rows:
            mine = {rules.norm(r["crime_type"]) for r in rows if r.get("crime_type")}
            near_types = {rules.norm(t) for t in semantic.crime_types_in(sentence)} or {rules.norm(t) for t in semantic.crime_types_in(before)}
            if mine and not near_types & mine:
                out.append(f"{raw} is not given with the crime type of its row")
        if summed and rows == []:
            if "average" in summed:
                unit = ev.average.get("per") if ev.average else dims[0].replace("_", " ") if len(dims) == 1 else None
                if unit and not re.search(rf"\b{unit.split()[-1]}(?:s|ly)?\b", sentence, re.IGNORECASE) and not re.search(r"\b(?:cada|por|al)\b", sentence, re.IGNORECASE):
                    out.append(f"does not say that the average is per {unit}")
            if "total" in summed and (table.limited or table.truncated) and not _LISTED.search(sentence):
                out.append(f"{raw} adds up the rows listed, not everything")
            if "total" in summed and "month" in dims and len({r.get("month") for r in table.rows}) > 1:
                months = {rules._MONTH_NUM[w] for w in _words_of(rules._blank_dates(sentence)) if w in rules._MONTH_NUM and (w not in ("may", "march") or re.search(rf"\b{w.title()}\b", sentence))}
                if len(months) == 1:
                    out.append(f"{raw} covers every month listed, not one")
        if counted == "complaints" and not any(x in " ".join(cols) for x in ("people", "victim", "population", "resident")) and re.match(r"\s+(?:\w+\s+)?(?:people|persons|residents|men|women|personas)\b", tail, re.IGNORECASE):
            out.append("says people, but the figures are complaints")
        if counted == "arrests" and "complaints" not in " ".join(cols) and re.match(rf"\s+(?:\w+\s+){{0,2}}?{_CRIME_PLURAL}\b", tail, re.IGNORECASE) \
                and not re.match(r"\s+(?:\w+\s+){0,2}?arrests?\b", tail, re.IGNORECASE):
            out.append("counts crimes, but the figures are arrests")
        if "hour" in dims and rows:
            for m in _CLOCK.finditer(sentence):
                hour = int(m["h"]) % 12 + (12 if m["ap"].lower() == "p" else 0)
                if hour not in {r.get("hour") for r in table.rows} or len(bound) == 1 and hour not in {r.get("hour") for r in rows}:
                    out.append(f"says {m[0]}, which is not the hour of the row")
    if limited_types and ("%" not in sentence or "crime_types" not in (ev.share_part or [])) and "share_part" not in out:
        named = set(semantic.crime_types_in(sentence))
        if _ALL_CRIME.search(sentence) and not re.search(r"\b(?:not|excluding|other)\b", sentence, re.IGNORECASE) or _BARE_CRIME.search(sentence) and not named:
            out.append("speaks of all crime, but the figures are limited to some types")
    if table.comparison and len(table.rows) == 1 and (m := re.search(r"\bfrom\s+(?P<a>[\d,.]*\d)[^.;]*?\bto\s+(?P<b>\d[\d,.]*\d|\d)", sentence, re.IGNORECASE)):
        row = table.rows[0]
        a, b = (float(x.replace(",", "")) for x in (m["a"], m["b"]))
        pairs = [(row[c], row[c.replace("earlier_", "later_", 1)]) for c in row if c.startswith("earlier_") and not c.endswith("_period") and c.replace("earlier_", "later_", 1) in row]
        if any(p and rules._close(a, p[1], 0.051) and rules._close(b, p[0], 0.051) and p[0] != p[1] for p in pairs if all(isinstance(x, int | float) for x in p)):
            out.append("gives the two periods' figures the wrong way round")
    return out


def problems(answer: str, checked: list, ev, table: rules.Table) -> list[str]:
    """Every word the evidence does not hold, and every claim in words the rows contradict."""
    if ev.intent != "data" or not ev.columns or not ev.scope:  # every compiled query says what it covers
        return []
    out: list[str] = []
    question = scope.asked(ev.question)
    held = _held(ev)
    notes = rules.norm(" ".join(map(str, ev.caveats)))
    cov = scope.Covered.of(ev.scope)
    units = {_unit(m) for m in _PER_UNIT.finditer(question)} | {d for d in table.dims()} | ({str(ev.average["per"])} if ev.average else set())
    figures = rules.text_numbers(answer)
    values = [r[c] for r in table.rows for c in table.columns if table.kinds.get(c) != "dimension" and isinstance(r.get(c), int | float)]
    before, spanish = "", semantic.language(answer) == "es"
    for a, b in rules._sentences(answer):
        sentence = answer[a:b]
        if not sentence.strip():
            continue
        if len(plain := rules.norm(sentence).strip(" .*-")) > 25 and plain in notes:
            continue  # a note of the evidence, repeated as it is
        strange = [w for w in _TOKEN.findall(_SKIP.sub(" ", sentence)) if not _known(w, held, spanish)]
        if strange:
            out.append("says what the result does not hold: " + ", ".join(repr(w) for w in dict.fromkeys(strange[:4])))
        bound = [(pos - a, raw, cs) for v, tol, raw, pos in figures if a <= pos < b
                 and (cs := [c for c in checked if any(rules._close(v, x, tol) or rules._close(v, -x, tol) for x, _ in c.values)])]
        for m in _PER_UNIT.finditer(sentence):
            if _unit(m) not in units:
                out.append(f"says '{m[0]}', but the figures are not for one {_unit(m)}")
        for m in _NEAR_TIME.finditer(sentence):
            if m[0].lower() not in question.lower() and rules.norm(m[0]) not in notes and not table.comparison:
                out.append(f"says '{m[0]}' for the period {ev.period or 'of the query'}")
        out += _order_claims(sentence, ev, table, question)
        out += _single(sentence, bound, table, ev, question)
        out += _figures(sentence, before, bound, table, ev) if bound else []
        if cov and cov.keys and (m := _CITY.search(sentence)) and not any(k.startswith("all_") or "share" in k for k in table.columns) \
                and "borough" not in table.dims() and not re.search(r"\b(?:not|isn't|rather\s+than)\b", sentence[:m.start()], re.IGNORECASE):
            out.append(f"says '{m[0]}', but the figures cover a smaller area")
        if values and all(v for v in values) and (m := _ZERO.search(sentence)) and not re.search(r"\b(?:location|coordinates|date|time|address)\b", sentence, re.IGNORECASE):
            out.append(f"says '{m[0]}', but the result has figures")
        before = sentence
    return list(dict.fromkeys(out))
