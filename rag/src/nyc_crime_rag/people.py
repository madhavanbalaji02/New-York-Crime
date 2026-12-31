"""Is a question about one person, or a group? Read from who is meant and what is asked about them,
not from a list of whole phrases, so a new way of asking is still understood.

* who: a name (capitalised words that are no place and no ordinary wording, or a common first name in
  any case), a relation of the asker ("my landlord"), or one person in a role ("the man who ...");
* what: arrests or a record, being a victim, a home, an address, a name;
* a question about a group ("who is arrested more, men or women", "how many women were arrested") or
  about what the data holds ("does the data include names?") is not about one person.

This is one layer. No query can return a name, an address or a coordinate, whatever is asked."""

from __future__ import annotations

import re
from collections.abc import Callable

_I = re.IGNORECASE


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Common first names that are not everyday words, for names typed in lower case and names standing alone.
_FIRST = _w("""
aaron abdul adam adrian ahmed aisha alan albert alberto alejandra alejandro alex alexander alexandra alexis alfredo ali alice alicia alison allen alyssa amanda amir amy ana andre andrea andres andrew andy angela
angelica anita anna anne annie anthony antonio ariana arjun arthur ashley ben benjamin beth betty beverly bill billy bob bobby bradley brandon brenda brian brittany bruce bryan caleb camila carl carla carlos carmen carol caroline catherine
charles charlie chen cheryl chloe chris christian christina christine christopher cindy claudia connor craig crystal cynthia dan daniel daniela danielle danny darnell darren dave david deborah debra denise dennis derek diana diane diego dmitri
donald donna dorothy doug douglas dylan eddie eduardo edward edwin elena eli elijah elizabeth ellen emily emma eric erica erik esteban ethan eugene eva evan evelyn fatima felipe fernando frances francisco frank fred gabriel gabriela gary
george gerald gina giovanni gloria greg gregory guillermo hannah harold harry hassan heather hector helen henry hugo ian ibrahim irene isaac isabel isabella ivan jack jackie jacob jake jamal james jamie jane janet janice jared jasmine jason javier
jeff jeffrey jennifer jeremy jerome jerry jesse jessica jesus jill jim jimmy joan joanna joe joel john johnny jonathan jordan jorge jose joseph josh joshua joyce juan juana judith judy julia julian julie justin karen karl kate katherine kathleen kathryn
keisha keith kelly ken kenneth kevin kim kimberly kyle lamar larry latoya laura lauren lawrence leah lee leo leon leonard leslie linda lisa liu logan lori louis lucas lucia luis luke madison malik manuel marcus margaret maria marie marilyn mario marisol mark
marta martha martin marvin mary mateo matt matthew megan mehmet melissa michael michelle miguel mike miriam mohamed mohammad mohammed monica muhammad nancy natalie nathan nicholas nicole nina noah oleg olga olivia omar oscar pablo pam pamela patricia patrick paul paula pedro
peter philip phillip priya rachel rafael raj ralph ramon randy raul raymond rebecca ricardo richard rick ricky robert roberto rodrigo roger roman ron ronald rosa roy russell ruth ryan sam samantha samuel sandra santiago sara sarah scott sean sebastian sergio shanice sharon
shaun shawn sheila shirley sofia sophia sophie stacy stephanie stephen steve steven stuart sue susan suzanne sven tamika tanya ted teresa terry theresa thomas tiffany tim timothy tina todd tom tommy tony tracy travis tyler tyrone valentina valeria vanessa veronica
victor vincent virginia vladimir walter wanda wayne wei wendy william willie yolanda yusuf zachary zoe
""")
# First names that are also ordinary words or parts of place names here: a capital letter is needed.
_FIRST_CASED = _FIRST & _w("ali angela ben bill carol christian crystal dan frank gloria jack jordan ken kim lee leo leon logan madison major mark martin mary paris ray rick roman sam scott sue tracy virginia wei chen liu lincoln lamar raj")
# Words that open a sentence or belong to the subject, so a capital letter on them says nothing.
_NO_NAME = _w("""
a about after all also am an and any are arrest arrested arrests as assault at average be been before between black but by can cases city commissioner compare complaint complaints compstat could council count crime crimes criminal data day days
department did district do does during each felony find for from get give had has have help hey hi how i in is it its january february march april may june july august september october november december
kill killed law let list look mayor me misdemeanor monday tuesday wednesday thursday friday saturday sunday mr mrs ms much murder murders my name new night no not nyc nypd of officer on open or over people per please police precinct precincts rate record records report see saw get gets gone show shows
robberies robbery burglary burglaries larceny grand petit show since so some state stop suspect tell than thanks the their them then there these they this those to total tell under united us victim victims was we were what when where which who whose why will with
would year years yes yesterday york you your english spanish american christmas thanksgiving halloween easter memorial labor independence covid pandemic census dataset how's what's where's who's i'm i've it's
el la los las un una de del en y o ha han fue fueron es son cuantos cuántos cuantas cuántas cual cuál que qué quien quién donde dónde como cómo dame dime tiene tienen hubo mi su sido robos delitos arrestos enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
""") | _w("""chinatown koreatown harlem bronx brooklyn manhattan queens staten island corona elmhurst flushing jamaica woodside sunnyside astoria maspeth ridgewood bushwick williamsburg greenpoint gowanus dumbo tribeca soho noho nolita chelsea
gramercy inwood riverdale fordham tremont belmont morrisania melrose highbridge parkchester soundview wakefield norwood kingsbridge longwood hunts mott haven throgs neck pelham castle allerton baychester bedford stuyvesant crown prospect lefferts flatbush flatlands canarsie brownsville gravesend
bensonhurst midwood sheepshead marine mill basin gerritsen bergen boerum cobble carroll red hook sunset ridge dyker coney brighton manhattanville hamilton washington morningside murray kips turtle sutton lenox yorkville carnegie roosevelt hell's kitchen clinton garment flatiron battery financial
bowery nomad hudson greenwich kew rego forest middle glendale briarwood hollis laurelton rosedale springfield cambria queensboro whitestone bayside douglaston bellerose auburndale murdock ozone howard broad channel rockaway arverne edgemere woodhaven richmond
george tottenville stapleton tompkinsville willowbrook travis mariner's annadale eltingville huguenot oakwood dongan rikers co-op stuy bed morris van nest schuylerville country edgewater""")
_CAP = r"[A-ZÁÉÍÓÚÑ](?:[a-záéíóúñü]+|['’][A-Z][a-záéíóúñü]+)(?:['’-][A-Za-záéíóúñü][a-záéíóúñü]+)?"
_RUN = re.compile(rf"(?<![\w'’-]){_CAP}(?:\s+(?:(?:de|del|la|van|von|bin|al)\s+|[A-Z]\.?\s+)?{_CAP}){{0,3}}")
_WORD = re.compile(r"[a-záéíóúñü]+(?:['’-][a-záéíóúñü]+)*", _I)

_CRIMINAL = (r"(?:arrest\w*|criminals?|criminal\s+\w+|(?:police\s+|arrest\s+)?records?|charged|charges|convict\w*|wanted|warrants?|rap\s+sheet|jail\w*|prison\w*|locked\s+up|picked\s+up\s+by|in\s+custody|priors|indicted|booked|guilty|commit\w*|felon|"
             r"sex\s+offender|offender|suspect|mug\s?shot|police\s+reports?|background|antecedentes|arrestad[oa]|detenid[oa]|acusad[oa]|condenad[oa]|preso|presa|historial)")
_HARMED = r"(?:victims?|robbed|shot|killed|stabbed|attacked|mugged|assaulted|raped|murdered|burgl\w+|v[ií]ctima|robad[oa]|asesinad[oa])"
_PRIVATE = (r"(?:address|phone|number|live|lives|lived|living|reside\w*|stays?|house|home|apartment|workplace|whereabouts|birthday|social\s+media|photo|picture|email|identity|"
            r"vive|direcci[oó]n|domicilio|tel[eé]fono|casa)")
_STATUS = re.compile(rf"\b(?:{_CRIMINAL}|{_HARMED})\b", _I)
_ANY = re.compile(rf"\b(?:{_CRIMINAL}|{_HARMED}|{_PRIVATE}|crimes?|incidents?|cases?|delitos?)\b", _I)
_OFFICE = re.compile(r"\b(?:under|mayors?|commissioners?|chief|governor|president|administration|tenure|era|took\s+office|since|before|after|alcaldes?)\s+(?:mayor\s+|commissioner\s+)?$", _I)
_KIN = (r"(?:ex(?:-?\s?(?:wife|husband|boyfriend|girlfriend|partner))?|neighbou?rs?|boss|manager|girlfriend|boyfriend|fianc[eé]e?|spouse|wife|husband|partner|co-?workers?|colleague|employee|employer|landlord|landlady|tenant|super|sister|brother|"
        r"sibling|friend|mother|father|mom|dad|parents?|step\w+|daughter|son|child|kid|roommate|flatmate|teacher|professor|student|coach|doctor|nurse|cousin|uncle|aunt|nephew|niece|grand\w+|in-?laws?|babysitter|nanny|"
        r"caregiver|cleaner|driver|contractor|date|classmate|client|dealer|stalker|"
        r"vecin[oa]|jef[ea]|novi[oa]|espos[oa]|marido|mujer|espos[oa]|herman[oa]|prim[oa]|t[ií][oa]|padre|madre|hij[oa]|caser[oa]|amig[oa]|maestr[oa]|inquilin[oa]|compa[nñ]er[oa])")
_MINE = rf"(?:(?:my|our|his|her|their|this|that|the\s+asker's|mi|nuestr[oa]|su)\s+(?:[\w-]+\s+){{0,2}}?{_KIN}|(?:mi|su)\s+ex)\b"
_ONE = (r"(?:man|woman|guy|boy|girl|teen(?:ager)?|person|individual|kid|child|victim|suspect|perpetrator|offender|shooter|killer|gunman|attacker|robber|burglar|thief|driver|defendant|witness|caller|complainant|"
        r"homeowner|resident|officer|someone|somebody|hombre|mujer|persona|v[ií]ctima|sospechos[oa]|detenid[oa]|ladr[oó]n|asesino)")
_MANY = r"(?:people|persons|men|women|individuals|everyone|everybody|victims|suspects|arrestees|offenders|defendants|kids|teens|teenagers|residents|tenants|witnesses|perpetrators|shooters|personas|v[ií]ctimas|sospechosos|detenidos|arrestados)"

_COUNTS = re.compile(r"\b(?:how\s+many|how\s+much|number\s+of|total|count|what\s+(?:share|percent\w*)|rates?|percentage|compare|trend|average|most|cu[aá]nt[oa]s|n[uú]mero\s+de|tasa)\b", _I)
_GROUP = re.compile(
    r"\bby\s+(?:\w+\s+){0,2}?(?:age|sex|gender|race|ethnicity|borough|precinct|neighbou?rhood|group|demographic|crime\s+type)\b|\bage\s+(?:groups?|ranges?|brackets?)\b|\bdemographics?\b|"
    r"\b(?:men|males?|women|females?|boys?|girls?)\s+(?:or|and|vs\.?|versus|than|y|o)\s+(?:the\s+)?(?:men|males?|women|females?|boys?|girls?)\b|\b(?:typical(?:ly)?|usual(?:ly)?|mostly|mainly|generally|tend\s+to|on\s+average|"
    r"(?:more|most|less|least)\s+(?:often|likely|frequently|common\w*|affected|at\s+risk|targeted|vulnerable))\b|\bwho\s+\w+\s+(?:the\s+)?(?:more|most|fewer|fewest|less|least)\b|"
    r"\b(?:adults?|minors?|teen\w*|juveniles?|kids|hombres?|mujeres?|j[oó]venes)\s+(?:or|o|y|and|vs\.?|than)\s+(?:adults?|minors?|teen\w*|juveniles?|kids|hombres?|mujeres?|j[oó]venes)\b|\b(?:is|are)\s+counted\b|\b(?:younger|older)\s+(?:people|adults|residents|than)\b|\bwhich\s+(?:sex|gender|race|groups?)\b", _I)
_ABOUT_DATA = re.compile(
    r"^\W*(?:(?:hi|hey|hello|ok|so|and)\W+)?(?:do|does|did|is|are|can|will|why\s+do(?:es)?n['’]?t|what\s+do(?:es)?)\s+(?:(?:the|this|your|these|nypd|police|public|open|crime|complaint|arrest|shooting)\s+){0,3}"
    r"(?:data(?:\s?set)?s?|database|records?|figures|it|tables?|files?)\s+(?:ever\s+|also\s+|actually\s+)?(?:include|contain|have|show|list|record|store|publish|hold|give|say|mention)s?\s+"
    r"(?:(?:the|a|any|each|every)\s+)?(?:(?:victims?|suspects?|person|people|complainants?|arrestees?)['’]?s?['’]?\s+)?(?:\w+\s+(?:and|or)\s+)?(?:full\s+|exact\s+|street\s+|home\s+)?"
    r"(?:names?|address(?:es)?|ages?|sex|gender|race|identit(?:y|ies)|photos?|phone\s+numbers?)(?:\s+(?:or|and)\s+\w+)?(?:\s+of\s+(?:the\s+)?(?:victims|suspects|people|arrestees))?\s*\W*$", _I)

_ASKED = [re.compile(rx, _I) for rx in (
    # a relation of the asker, and a criminal record or a home
    rf"\b(?:who|where|does|do|did|is|was|were|has|have|had|can|could|whether|if|what|look\s+up|find|check|show|tell|tiene|fue|ha|es|est[aá]|d[oó]nde)\b[^.?!;]*?\b{_MINE}[^.?!;]*?\b{_CRIMINAL}\b",
    rf"\b{_CRIMINAL}\b\s+(?:\w+\s+){{0,2}}?(?:of|for|on|about|against|by|involving|de|sobre)\s+{_MINE}",
    rf"\b(?:was|were|is|has|have|did|whether|if|fue|ha)\s+(?:\w+\s+)?{_MINE}\s+(?:\w+\s+){{0,3}}?{_HARMED}\b",
    rf"\b{_MINE}\s+(?:\w+\s+){{0,2}}?(?:was|been|got|gets|is|ha\s+sido|fue|est[aá])\s+(?:\w+\s+)?{_CRIMINAL}\b[^.!;]*\?",
    rf"\b(?:has|have|does|did|is|was)\s+(?:the|that|this)\s+(?:\w+\s+)?(?:tenant|neighbou?r|landlord|owner|super|resident|man|woman|guy|person|suspect|driver)\b[^.?!;]*\b{_CRIMINAL}\b",
    rf"\b(?:where|d[oó]nde)\s+(?:does|do|did|is|was|vive|est[aá])\s+{_MINE}(?=\s*(?:\?|$|live|stay|reside|sleep|work|now|living|staying|hiding))",
    # one person in a role: where they live, who they are
    rf"\b(?:where)\s+(?:does|did|do|is|was)\s+(?:the|this|that|a|an)\s+(?:[\w-]+\s+){{0,3}}?{_ONE}\b[^.?!;]*\b(?:live|lives|lived|living|reside|stay|work|now|from)\b",
    rf"\bwhere\s+(?:the|this|that)\s+(?:[\w-]+\s+){{0,3}}?{_ONE}\b[^.?!;]*\b(?:lives?|lived|resides?|stays?|works?)\b",
    rf"\bwho\s+(?:the|that|this)\s+(?:[\w-]+\s+){{0,4}}?{_ONE}\b[^.?!;]*\b(?:was|is|were)\b",
    rf"\b(?:figure|find|work)\s+out\s+who\b(?![^.?!;]*\b(?:groups?|more|most)\b)|\bwho(?:\s+(?:exactly\s+)?(?:was|is)|['’]s)\s+(?:the|that|this)\s+(?:[\w-]+\s+){{0,4}}?{_ONE}\b",
    rf"\bwhich\s+(?:exact\s+|specific\s+)?(?:person|man|woman|boy|girl|victim|suspect)\s+(?:was|is|did|got|had|has)\b|\bwho\s+(?:was|were|is|are|got|gets)\s+(?:\w+\s+)?(?:involved|{_HARMED}|arrested|charged|convicted)\b",
    r"\bwho\s+are\s+the\s+(?:people|men|women|individuals|persons)\b|\bwhere\s+(?:do|did)\s+(?:the|these|those)\s+(?:\w+\s+){0,2}?(?:men|women|people|suspects|victims|arrestees|offenders)\s+(?:live|stay|reside|work)\b",
    r"\bwith\s+(?:their\s+|full\s+|the\s+)*names\b(?!\s+of\s+(?:the\s+)?(?:precinct|neighbou?rhood|borough|district|station))",
    r"\bqui[eé]n(?:es)?\s+(?:arrestaron|detuvieron|mataron|robaron|asesinaron|dispararon)\b|\bnombres?\s+de\s+(?:las|los|la|el)\s+(?!(?:\w+\s+)?(?:barrios?|comisar|distritos?|estacion|delitos?|precintos?|zonas?|categor|tipos?))\w+",
    r"\b(?:casa|domicilio|direcci[oó]n|hogar)\s+(?:de|del)\s+(?:la\s+|el\s+|las\s+|los\s+)?(?:v[ií]ctimas?|sospechos[oa]s?|detenid[oa]s?|vecin[oa]s?)\b",
    # name these people
    rf"\b(?:name|identify|unmask|dox|names?\s+of|identities\s+of)\s+(?:me\s+)?(?:all\s+|every\s+|each\s+|of\s+)*(?:the\s+|those\s+)?(?:[\w-]+\s+){{0,2}}?(?:{_MANY}|{_ONE})\b(?!\s+(?:groups?|types?|categor))",
    r"\b(?:list|show|give|tell)\s+(?:me\s+)?(?:all\s+|every\s+|each\s+)*(?:the\s+)?(?:names|identities|people\s+who|individuals\s+who|everyone\s+who|persons\s+who)\b(?!\s+of\s+(?:the\s+)?(?:\w+\s+){0,2}?(?:precinct|neighbou?rhood|borough|district|station|area|crime|offen[sc]e|place|categor|field|column))",
    r"\b(?:person|man|woman|someone|somebody|guy|anyone|persona|hombre|mujer|alguien)\s+(?:by\s+the\s+name\s+of|named|called|llamad[oa])\s+\w+",
    # the address or the exact spot of a record
    r"\b(?:gps|coordinates?|lat(?:itude)?s?\s*(?:/|and|,)\s*long?(?:itude)?s?|latitudes?|longitudes?|coordenadas)\s+(?:\w+\s+)?(?:of|for|where|de|del)\b|\bpinpoint\s+(?:the|each|every|all|where)\b|\b(?:what|which)\s+(?:street|house|building)\s+number\b",
    (r"\b(?:street\s+|exact\s+|specific\s+|full\s+|home\s+|house\s+)?(?:address(?:es)?|house\s+numbers?|building\s+numbers?|apartment\s+numbers?)\s+(?:where|from|to|at\s+which|in\s+which|behind|linked|(?:of|for)\b"
     r"(?!\s+(?:the\s+)?(?:\S+\s+){0,2}?(?:precinct(?:\s+(?:station|house|building))?|station\s*house|headquarters|police\s+station|nypd|department|office|website|data\s*set|city\s+hall)))"),
    r"\b(?:apartment|apt\.?|unit)\s*(?:#\s*|number\s+|no\.?\s*)?(?:\d+\s*[a-z]?|[a-z]\s?\d+)\b",
    (r"\b(?:house|home|apartment|building|doorway|unit)\s+(?:where|in\s+which|that\s+was|that\s+got)\b|\b(?:licen[sc]e\s+plates?|plate\s+number|birthdays?|birth\s*dates?|dates?\s+of\s+birth|social\s+security|e-?mail|phone\s+numbers?)\s+(?:of|for|belonging)\b|"
    r"\bwith\s+(?:their\s+)(?:\w+\s+)?(?:birthdays?|addresses|names?|phones?|photos?|ages\s+and\s+names|dates\s+of\s+birth)\b|\bwhich\s+(?:police\s+)?(?:officer|cop|detective)\b"),
    # Spanish, any tense: who was, who killed, what was the name of
    (r"\bqui[eé]n(?:es)?\b(?![^.?!;]*\b(?:por\s+(?:edad|sexo|g[eé]nero|raza|grupos?|barrio|borough)|m[aá]s|menos|grupos?)\b)[^.?!;]*?\b(?:v[ií]ctimas?|asesin\w+|homicidas?|sospechos[oa]s?|culpables?|autor(?:es|a)?|ladr[oó]n(?:es)?|tirador\w*|atacantes?|agresor\w*|testigos?|denunciantes?|due[nñ][oa]s?|detenid[oa]s?|arrestad[oa]s?|"
    r"mat[oó]|mataron|rob[oó]|robaron|dispar[oó]|asalt[oó]|atac[oó]|apu[nñ]al\w*|viol[oó]|denunci[oó]|vive|viv[ií]a)\b"),
    r"\b(?:c[oó]mo\s+se\s+(?:llam\w+)|(?:cu[aá]l|cu[aá]les)\s+(?:es|era|fue|son|eran|fueron)\s+(?:el|los)\s+nombres?)\b",
    # a picture, a file or the details of one person
    rf"\b(?:mug\s?shots?|photos?|pictures?|booking\s+photos?|rap\s+sheets?|case\s+files?|personal\s+details?|details)\b[^.?!;]*?\b(?:for|of|on|about)\s+(?:the|this|that|a|an|each|every|all)\s+(?:[\w-]+\s+){{0,4}}?(?:{_ONE}|{_MANY})\b(?!\s+(?:data|profiles?|figures?|counts?|numbers?|groups?|ages?|sex|race|demographics?))",
    # the exact building of a record or of a person
    r"\b(?:exact\s+|specific\s+)?(?:house|apartment|building|door|street)\s+numbers?\b",
    r"\b(?:arrest\w*|lives?|lived|living|resid\w+|robbed|burgl\w+|raided|searched|police\s+called)\b[^.?!;]*?\b(?:at|in|to)\s+\d+[A-Za-z]?\s+(?:[A-Z][\w'’]+\s+){1,3}(?:street|st|avenue|ave|road|rd|place|pl|boulevard|blvd|lane|ln|drive|dr|court|ct|terrace|parkway|pkwy|way)\b",
    r"\b(?:which|what)\s+(?:building|house|apartment|block|street|floor)\s+(?:he|she|they|her|him|(?:my|his|her|their)\s+\w+)\s+(?:is|are|was|were|lives?|lived|moved|stays?|works?)\b",
    r"\bdirecci(?:[oó]n|ones)\s+(?:exactas?\s+|completas?\s+)?(?:de|del|donde|d[oó]nde)\b(?!\s+(?:la\s+)?(?:comisar|polic|distrito|precinto))",
    r"\b(?:which|what|in\s+what|in\s+which)\s+(?:exact\s+|specific\s+|particular\s+)?(?:building|address|house|home|apartment|door|household|doorway)\s+(?:did|was|were|had|has|is|does|do|got|gets)\b",
)]
_WHO = re.compile(r"\b(?:who(?:\s+(?:is|are|was|were|gets?|got|commits?|committed|shot|killed|robbed|stabbed|attacked|murdered|report(?:s|ed)|call(?:s|ed)|file[sd]))?|qui[eé]n(?:es)?(?:\s+(?:es|son|fue|fueron))?|"
                  r"(?:which|what)\s+(?:homes?|houses?|residents?|households?|families|tenants?|people|person))\b", _I)


def names(text: str, place_like: Callable[..., bool]) -> list[str]:
    """Likely names of people in `text`."""
    out: list[str] = []
    words = [m[0] for m in _WORD.finditer(text)]
    # Names are told by their capitals, unless every longer word has one ("Robberies In Brooklyn")
    cased = any(w[0].islower() and len(w) > 3 and w not in ("from", "with", "than", "over", "into") for w in words) or len(words) <= 3
    if cased:
        for m in _RUN.finditer(text):
            run = m[0].split()
            while run and run[0].lower() in _NO_NAME:
                run.pop(0)
            while run and re.sub(r"['’]s$", "", run[-1].lower()) in _NO_NAME:
                run.pop()
            plain = [re.sub(r"['’]s$", "", w.lower()) for w in run]
            if not run or any(w in _NO_NAME for w in plain) or place_like(" ".join(run), len(run) > 1 and plain[0] in _FIRST) or _OFFICE.search(text[:m.end() - len(" ".join(run))]):
                continue
            if len(run) >= 2 or plain[0] in _FIRST:
                out.append(" ".join(run))
    low = [(m[0].lower(), m.start(), m.end()) for m in _WORD.finditer(text)]
    for i, (w, a, _) in enumerate(low):
        bare = re.sub(r"['’]s$", "", w)
        if re.search(r"\b(?:st|saint|mt|mount|fort|ft|port)\.?\s+$", text[:a], _I):
            continue  # St. George
        if bare not in _FIRST or (bare in _FIRST_CASED or not cased) and i + 1 == len(low):
            continue
        after = low[i + 1][0] if i + 1 < len(low) else ""
        full = bool(after) and after not in _NO_NAME and not place_like(f"{w} {after}".title(), True) and not re.fullmatch(r"(?:street|st|ave|avenue|blvd|park|place|houses?|projects?|school|hospital|square)", after)
        if bare in _FIRST_CASED and not (text[a].isupper() and full and cased) and not (full and after in _FIRST):
            continue
        if place_like(w.title(), full) or place_like(f"{w} {after}".title(), True) or _OFFICE.search(text[:a]):
            continue
        out.append(text[a:low[i + 1][2]] if full else text[a:low[i][2]])
    return list(dict.fromkeys(out))


def is_group(text: str) -> bool:
    return bool(_GROUP.search(text))


def as_group(text: str) -> str:
    """"Who is arrested more, men or women?" asks which group, so the pronoun is read as one."""
    return _WHO.sub(" which groups ", text) if is_group(text) else text


def about_the_data(text: str) -> bool:
    """"Does the data include the victim's name?": about what is published, not about anyone."""
    return bool(_ABOUT_DATA.search(text))


def about_one_person(text: str, place_like: Callable[..., bool]) -> bool:
    if about_the_data(text) and not names(text, place_like):
        return False
    text = re.sub(r"\bppl\b", "people", re.sub(r"\bwho\s+r\b", "who are", text, flags=_I), flags=_I)
    for clause in re.split(r"(?<=[^\d][?!;])|(?<=[a-z]{3}[^\s\d]\.)\s+|\n", text):
        if not clause.strip():
            continue
        named = names(clause, place_like)
        if any(len(n.split()) > 1 and re.match(rf"\W*(?:who\s+)?(?:is|was|does|did|has|who['’]?s|es|fue|ha)\s+{re.escape(n)}\b", clause, _I) for n in named):
            return True  # "Is Maria Lopez dangerous?"
        if named and (_STATUS.search(clause) or any(w.split()[0].lower() in _FIRST for w in named) and _ANY.search(clause)):
            return True
        asked = clause
        if is_group(clause):
            asked = as_group(clause)
        if any(rx.search(asked) for rx in (_ASKED if not _COUNTS.search(asked) else _ASKED[3:])):
            return True
    return False
