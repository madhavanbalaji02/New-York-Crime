"""Where every word of a question goes: a limit the plan holds, a limit nothing here can apply,
a word in a limiting position nobody knows, or ordinary wording.

The compiler proves that a limit *in the plan* reaches the query. This module looks at the step
before: words of the question that never became part of the plan. It reads the sentence, not a
list of forbidden phrases, so a limit nobody thought of ("of delivery workers", "gun robberies",
"per square mile") is noticed by where it stands:

* supported: read by the same code that fills or checks the plan (areas, dates, crime types, felony
  or misdemeanor, age group, sex, attempted, subway, breakdowns, measures);
* unsupported: known, and no field can hold it (limits.py says which and what to offer instead);
* ambiguous: an unknown word that limits what is counted: before the counted noun, after a
  preposition or a relative word, or a negation of something. The chat says so and gives no figure;
* conversational: everything else. An unknown word there ("I'm curious", "roughly", a verb nobody
  listed) is ignored, so an unusual way of asking is not refused.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from nyc_crime_rag import meaning, scope, semantic

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\$?\d[\d,.]*%?|[^\w\s]")


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


# What is counted. A word right before one of these limits it.
NOUN = re.compile(
    r"\b(?:crimes?|crime['’]s|criminal(?:ity)?|complaints?|incidents?|offen[sc]es?|reports?|cases?|arrest(?:s|ed|ees?|ing)?|shootings?|shot|victims?|"
    r"suspects?|perpetrators?|people|persons?|residents|felon(?:y|ies)|misdemeanou?rs?|violations?|gunfire|"
    r"delitos?|cr[ií]menes|denuncias?|incidentes?|arrestos?|detenid[oa]s?|detenciones|arrestad[oa]s?|v[ií]ctimas?|sospechosos?|personas|tiroteos?|"
    r"delincuencia|criminalidad)\b", re.IGNORECASE)
# Words that tie what follows to what is counted.
_TIES = _w("of with by involving involved involve involves against on at in near over under between from without using during that who whom "
           "whose which where when while inside outside within beyond per than around across along among via because due targeting "
           "targeted about toward towards after before above below behind beside off onto throughout amid despite like unlike "
           "de con por contra en sobre bajo entre desde sin durante que quien quienes donde cuando cerca del al para tras seg\u00fan")
_NOT = _w("not no never none neither nor non without except excluding excluded besides minus but n't ni nunca excepto salvo")
# Verbs of being and doing: "robberies that were random" reaches back through these.
_AUX = _w("is are was were be been being am 's 're do does did done has have had having can could will would should may might must "
          "get gets got getting es son era eran fue fueron ser sido est\u00e1 est\u00e1n estaba hay hubo hab\u00eda ha han")
_DET = _w("a an the this that these those my your his her its our their some any all each every both such one ones only just "
          "very most more less least el la los las un una unos unas lo su sus este esta estos estas ese esa cada todo toda todos todas m\u00e1s menos")
# Ordinary wording of a question about counts, in English and Spanish. A word is here because it does
# not limit what is counted, whatever stands around it.
_ORDINARY = _w("""
a about above account accounts according across actual actually add added after again against ago agree ahead all almost along already also although altogether always
am amount amounts an and annual annually another answer any nobody anybody anyone anything anyway anywhere app apparently appear appears approximately
are area areas around as aside ask asked asking at available average averages away back bad badly basically basis be became because become been before began begin
being believe below best better between big bigger biggest bit both breakdown breakdowns break breaking brief briefly but by calculate call called came can cannot care cases casual cause
census center chance change changed changes changing chart charts check checking city citywide class clear climb climbed climbing collected column combined come comes commit committed common commonly
compare compared compares comparing comparison compile compiled complete concern concerned confirm consider considered consistently correct could count counted counting counts couple course cover covering covers
crime curious current currently daily data database date dates day days decline declined declining decrease decreased decreasing department describe detail detailed details did differ difference differences different differently
display distribution district districts do document does doing done don't down draw drop dropped dropping during each easy either else end ended ends enough entire entirely equal especially estimate estimated etc even ever every
everyone everything exact exactly example experience experienced experiencing explain exist extract face faced facts fair fairly far fast faster fell fewer fewest figure figures file filed final finally find fine first five focus follow following for
four frequent frequently friend from full fully fun further gave general generally get gets getting give given gives giving glad go goes going gone good got government grab graph graphs great greater greatest
grew group grouped groups grow growing growth guess had half happen happened happening happens has have having he head headed heading hear heard hello help helpful her here hey hi high higher highest him his historic historical historically history hit hits hold home hope hour hourly hours how
however hundred i idea if important in include included includes including increase increased increases increasing indeed info inform information informed inside instead interest interested interesting into involved is it its itself job judge just keep key kind kinds know known large larger largest last late lately later latest
layout lead leading least less let let's level levels like likely line list listed listing lists little live lived lives living local locate log logged logs long longer look looked looking looks lot lots love low lower lowest made main mainly make makes making many map mark matter matters may maybe me mean meaning means measure measured measures median meant
meet mention mentioned met million mind minimum maximum month monthly months more morning's most mostly move moved moving much my myself name namely near nearly need needed needs neighborhood neighborhoods neighbourhood neighbourhoods net new news next nice nine no normal normally not note noted notes nothing notice noticed now number numbers nypd observed obtain obviously occur occurred occurring occurs
of off offense official officially often oh ok okay on once one ones online only onto open opposed or order ordered other others otherwise our out over overall overview own part particular particularly past people per percent percentage percentages perhaps period periods person pick picture piece place placed places plain plan planning plans please plot plus point points policy
everywhere anywhere popular population portion possible possibly precinct precincts precise precisely present presented presents pretty prevalent previous previously primary print prior probably problem problems produce project proportion provide provided public publish published pull put question questions quick quickly quite raise raised ran range rank ranked ranking rankings ranks rate rates rather ratio reach reached read reading real really reason reasonably recent recently record recorded recording records reduce reduced reduction refer regarding registered regular related relation relative relatively remain
remained remind report reported reportedly reporting reports request research resident residents respect respective respectively rest result results return right rise rises rising rose rough roughly round row run running rundown safe safer safest said same sample saw say saying says scale scope second section see seeing seem seems seen sees send sense separate separated separately service set several severe shape share shared shift short should show showed showing shown shows side significant significantly similar simple simply since single
situation six size slice small smaller smallest so some somebody someone something sort sorted sorts sound source sources specific specifically split spread stack stand standing stands start started state statement station stations statistic statistical statistics stats status stay staying still story student studying study stuff such suffer suffered sum summarise summarize summary summed supposed sure surge surged system table tables take taken takes taking talk talking tally tell telling ten tend tends term terms than thank thanks that the their them themselves
then there these they thing things think thinking third this those though thought thousand three through throughout thus tied time times title to today together told too took top topic total totaled totalled totals touch toward track tracked trend trending trends tried trouble true truth try trying turn turned two type types typical typically under understand unique unit until up update updated updates upon us use used useful user using usual usually value values various versus very view visual visualize visualise vs walk want wanted wants was way ways we week's week weeks weekly well went were what what's whatever when where whether which while who whole whom whose why wide will wish
with within without wonder wondered wondering word words work working works world worse worsen worsened worst worth would write writing wrong year yearly years yes yet yield you your yours zero
witness witnessed register registers clocked tallied notched posted post endure endured compute computed tabulate determine identify fetch retrieve pulled seek seeking gather analyse analyze analysis assess examine explore evaluate illustrate outline highlight compiled handle handled
mid affected affects affecting commits committing described describe publishes collects collect adjust adjusted normalize normalized control controlling proportionally capita headcount cumulative respectively side-by-side number-one leader leaders leading board overnight's
approx rough ballpark maximum minimum peak peaked busiest busy quiet quietest heaviest lightest hottest worst-hit hardest hot commonest rarest rare frequent dominant major minor serious trending
article assignment blog book briefing college colleague boss coworker customer daughter son wife husband mom dad mother father family kid's landlord presentation paper teacher thesis essay homework newsletter reporter journalist researcher analyst lawyer realtor dashboard excel spreadsheet slide slides csv format bullet bullets sentence paragraph
heads-up pandemic covid lockdown era moment apartment rent renting buy buying relocate relocating considering visit visiting commute commuting
actually honestly frankly kindly hopefully evidently anyways alright cool awesome yep nope sorry pls plz thx btw lol hmm um uh so-called whats hows im ive id youre dont didnt cant wont isnt arent wasnt werent theres
""")
_ORDINARY_ES = _w("""
a adem\u00e1s ahora algo alg\u00fan alguna algunos al alto alta altos altas ambos a\u00f1o a\u00f1os antes aproximadamente aqu\u00ed as\u00ed aumentado aumentaron aument\u00f3 aumento aumentar ayuda ayudar bajado bajar bajaron baj\u00f3 bajo baja barrio barrios bien borough boroughs buenas buenos busco cada cambi\u00f3 cambio cambiado cambiaron cantidad casi categor\u00eda ciudad como c\u00f3mo comisar\u00eda comisar\u00edas com\u00fan comunes comparado
comparar compara comparaci\u00f3n con conocer cometidos cometieron creo cu\u00e1l cu\u00e1les cual cuales cu\u00e1ndo cu\u00e1nto cu\u00e1nta cu\u00e1ntos cu\u00e1ntas cuanto cuanta cuantos cuantas dame dar datos de decir decirme del denunciados denunciaron denunciado d\u00eda d\u00edas diferencia diga dime disminuido disminuy\u00f3 disminuyeron distrito distritos d\u00f3nde e el ella ellos en entre era es esa ese eso esos esta est\u00e1 est\u00e1n estad\u00edsticas este esto estos favor fue fueron general gr\u00e1fico gr\u00e1fica gracias gran grande ha haber hab\u00eda han hasta hay hizo hola hora horas hubo igual
incluye informaci\u00f3n informe juntos la las le lista lo los lugar lugares m\u00e1s mayor mayores me media menor menos mes meses mi mientras mostrar muestra mu\u00e9strame mucho mucha muchos muchas muy necesito no nos n\u00famero n\u00fameros o ocurren ocurre ocurrieron ocurri\u00f3 otra otro otros para parte pasado pasados pasaron pas\u00f3 periodo per\u00edodo pero persona policiales por porcentaje primer primero produjeron producen promedio proporci\u00f3n puede puedes pueden que qu\u00e9 quiero quisiera ranking registrado registrados registradas registr\u00f3 registraron relaci\u00f3n reportado reportados reportadas reportaron reporte resumen
edad edades sexo robo robos asalto asaltos saber se seg\u00fan ser si s\u00ed sido sobre solo s\u00f3lo son su subido subieron subi\u00f3 sucedieron tabla tambi\u00e9n tasa tasas tener tiene tienen tipo tipos todo todos toda todas tot\u00e1l total totales tuvo tuvieron tendencia un una uno unos us\u00f3 usted veces ver vez y ya zona zonas nueva york ny nyc residentes habitantes
""")
_ORDINARY_ALL = _ORDINARY | _ORDINARY_ES | _DET | _AUX
# Ordinary around a question ("my boss wants the figures"), a limit when tied to what is counted
# ("assaults by a boss", "student robberies", "robberies at work").
_SITUATED = _w("""
friend friends boss bosses coworker coworkers colleague colleagues customer customers client daughter daughters son sons wife wives husband husbands mom dad mother mothers father fathers parent parents family families kid kids landlord landlords
teacher teachers student students lawyer lawyers realtor reporter reporters journalist researcher analyst college school class work working home homes online open opened reopened closed cold hot warm rain raining snow snowing weather late early casual
commute commuting visit visiting visitors rent renting income money cash phone phones apartment apartments police government private public witness witnesses witnessed book paper picture walk walking running living alone together sleep sleeping
hard fast quick long big small little happy fun good bad single unique random stand buy buying entrance entrances platform exit exits party meeting job jobs lunch dinner nothing nobody somebody someone anybody mental policy presentation newsletter
""")
# Words a reply may quote back. Ours, not the visitor's: a word that is not here is pointed at, not repeated.
_LIMITING = _w("""
flood flooded flooding zone zones random targeted gang gangs related domestic hate bias tourist tourists homeless immigrant immigrants teenager teenagers teen teens elderly senior seniors delivery worker workers driver drivers
passenger passengers taxi cab bus buses car cars vehicle vehicles truck trucks bike bikes bicycle bicycles scooter scooters motorcycle motorcycles store stores shop shops bank banks bodega bodegas restaurant restaurants bar bars
hotel hotels hospital hospitals church churches park parks playground playgrounds campus campuses bridge bridges tunnel tunnels beach beaches garage garages street streets corner corners building buildings weapon weapons gun guns
knife knives alcohol drug drugs unsolved solved investigation investigations square mile miles vacant abandoned public housing employee employees owner owners pedestrian pedestrians cyclist cyclists nurse nurses doctor doctors
""")
PUBLIC_WORDS = _ORDINARY_ALL | _TIES | _NOT | _SITUATED | _LIMITING
_PRONOUN = _w("it they he she i we you someone somebody anyone nobody everybody victim victims person people suspect suspects")
# Whole phrases that limit nothing though a word in them might look like it.
_TALK = [re.compile(rx, re.IGNORECASE) for rx in (
    # Who recorded it, and that it was recorded: true of every row, so no limit. A closed set of verbs.
    (r"\b(?:did|does|do|has|have|had)\s+(?:the\s+)?(?:nypd|police(?:\s+(?:officers|department))?|officers|cops|department|authorities)\s+(?:actually\s+)?"
     r"(?:record|report|log|receive|document|register|note|count|take|handle|make|get|see|have|file|publish|list|arrest)(?:e?d)?\b"),
    r"\b(?:received|documented|registered|catalogu?ed|entered|lodged|submitted|noted|filed)\b(?=\s+(?:in|by|for|from|with|on|during|across|citywide)\b|\s*[?.!,]|\s*$)",
    r"\b(?:is|are|was|were|be|been|have|has|had)\s+(?:\w+\s+)?on\s+(?:the\s+)?(?:file|record|the\s+books)\b|\bon\s+(?:file|the\s+books)\b",
    r"\b(?:show(?:s|ed|n)?|turn(?:s|ed)?|come|comes|came)\s+up\s+in\s+(?:the\s+|your\s+)?(?:\d{4}\s+)?(?:data|records?|figures|numbers|reports?|statistics|stats|database)\b",
    r"\b(?:years?|months?)\s+(?:earlier|later)\b", r"\b(?:typical|average|normal|usual)\s+(?:year|month)\b", r"\bnew\s+year['’]?s\s+(?:eve|day)\b",
    r"\bduring\s+(?:the\s+)?(?:covid(?:-19)?|pandemic)\b(?=\W+(?:in\s+)?(?:19|20)\d\d\b)",  # the years say which period
    r"\b(?:I|we)\s+(?:hear|heard|read|saw|think|thought|believe|feel)\s+(?:that\s+)?(?:overall\s+)?crime\s+(?:is|was|has)\b", r"\bhow\s+many\s+(?:residents|people|inhabitants)\s+live\s+in\b",
    r"\b(?:nobody|no\s+one)\s+I\s+know\b", r"\bcalculated\s+(?:rates?|percentages?|shares?|changes?)\b", r"\bsupporting\s+(?:data|figures|numbers)(?:\s+and\s+(?:the\s+)?query)?\b",
    r"\b(?:rack(?:s|ed)?\s+up|unfold(?:s|ed)?)\b", r"\b(?:the\s+)?(?:key|main|basic|headline)\s+(?:numbers?|figures?|stat(?:istic)?s)\b",
    r"\b(?:what|which)\s+parts?\s+of\s+(?:the\s+city|town|nyc|new\s+york)\b", r"\bis\s+(?:that|this|it)\s+(?:right|true|correct|accurate)\b",
    r"\b(?:many\s+)?thanks?(?:\s+you)?\s+(?:in\s+advance|so\s+much|a\s+(?:lot|million|bunch))\b", r"\bif\s+(?:you\s+(?:have|can|could|would|don['’]?t\s+mind)(?:\s+(?:it|them|that))?|possible|available|that['’]?s\s+(?:ok|okay|possible))\b",
    r"\bby\s+the\s+way\b", r"\bin\s+(?:other\s+words|short|general|particular|fact|detail|total|all|a\s+nutshell|terms\s+of|comparison)\b",
    r"\b(?:as|in|with|using|into|on)\s+an?\s+(?:\w+\s+)?(?:table|charts?|graph|plot|list|map|sentence|paragraph|summary|spreadsheet|bar\s+\w+|line\s+\w+|slide|format)\b",
    r"\b(?:bar|line|pie|column)\s+(?:chart|graph|plot)\b",
    (r"\bfor\s+(?:a|an|my|our|the|some|this)\s+(?:\w+\s+){0,3}?(?:project|class|report|article|story|paper|presentation|assignment|essay|thesis|meeting|"
    r"newsletter|job|work|school|homework|study|research|talk|blog|client|boss|editor|podcast|book|reference|record|comparison|context|dashboard)\b"),
    r"\bfor\s+(?:reference|context|work|school|research|comparison|fun|me|us|now|sure|example|instance|starters|once)\b",
    r"\b(?:on|off)\s+the\s+(?:whole|record|books|top\s+of\s+your\s+head)\b", r"\bat\s+(?:all|least|most|once|first|last|a\s+glance|the\s+moment)\b(?!\s+\d)",
    r"\bof\s+(?:course|interest|note|all\s+(?:kinds|types|sorts))\b", r"\bas\s+(?:far\s+as|well\s+as|well|much\s+as|many\s+as|of|opposed\s+to|a\s+whole|a\s+result|usual)\b",
    r"\b(?:i['’]?m|i\s+am|we['’]?re|we\s+are)\s+(?:just\s+)?(?:curious|wondering|interested|trying|looking|asking|not\s+sure)\b(?:\s+(?:to|in|for|if|about|whether))?",
    r"\b(?:not\s+(?:sure|only|just|necessarily|to\s+mention)|why\s+not|or\s+not|if\s+not|no\s+(?:idea|rush|worries|problem|matter)|don['’]?t\s+(?:know|mind|worry|need|want|understand|think))\b",
    r"\b(?:do\s+not|don['’]?t|please\s+do\s+not|never)\s+(?:describe|call|label|add|average|estimate|guess|round|assume|speculate|explain|say|make\s+up|invent|write)\b[^.?!;]*",
    r"\b(?:identify|mark|show|flag|treat(?:ing)?)\s+missing\s+data\b[^.?!;]*",
    r"\bwith\s+(?:regard|respect|regards)\s+to\b", r"\bin\s+regards?\s+to\b", r"\bwhen\s+it\s+comes\s+to\b", r"\bwhen\s+you\s+(?:adjust|account|control)\s+for\b",
    r"\bin\s+(?:the\s+)?(?:nypd|police|official|public|open)\s+(?:data|records?|figures|statistics|database)\b", r"\b(?:reported|recorded|published|counted|logged|filed|collected|released|provided|registered|tracked|made|arrests?|data|figures|numbers|statistics)\s+(?:\w+\s+)?by\s+(?:the\s+)?(?:nypd|police|cops|authorities|compstat|city)\b",
    r"\b(?:from|to|with)\s+(?:the\s+)?(?:nypd|police|cops|authorities|compstat|city)\b", r"\bby\s+(?:the\s+)?(?:nypd|compstat|city)\b",
    r"\b(?:where|which\s+area)\s+(?:i|we|he|she|they)\s+(?:live|lives|work|works|stay|moved)\b",
    r"\bin\s+(?:the\s+)?(?:numbers|figures|percent(?:age)?\s+terms|absolute\s+terms|raw\s+numbers|order|descending\s+order|ascending\s+order|play|contrast|question|mind)\b",
    r"\b(?:over|across|through(?:out)?)\s+(?:the\s+)?(?:time|years|period)\b", r"\bfrom\s+(?:most|least|highest|lowest)\s+to\s+(?:most|least|highest|lowest)\b",
    r"\bout\s+of\s+(?:all|every|curiosity|the)\b", r"\bin\s+relation\s+to\b", r"\bside\s+by\s+side\b", r"\bnumber\s+one\b",
    r"\bpor\s+favor\b", r"\ben\s+(?:total|general|promedio|comparaci[oó]n)\b",
)]
_BREAKDOWN = re.compile(
    r"\b(?:broken\s+(?:down|out)|split|grouped|sorted|ranked|ordered|by|per|each|every|which|what|across|cada|por|qu[eé]|all|five|the)\s+(?:the\s+|all\s+|five\s+)*(?:nypd\s+|police\s+|city\s+council\s+|subway\s+)?"
    r"(?:year|month|hour|day(?:\s+of\s+the\s+week)?|weekday|time\s+of\s+(?:the\s+)?day|borough|precinct|neighbou?rhood|(?:council\s+)?district|station|"
    r"(?:crime\s+|offen[sc]e\s+)?(?:type|category|kind)|age(?:\s+group)?|sex|gender|race|law\s+category|severity|a[nñ]o|mes|hora|d[ií]a|distrito|barrio|comisar[ií]a|tipo)s?\b|"
    r"\b(?:age\s+groups?|crime\s+types?|council\s+districts?|subway\s+stations?|(?:law|crime|offen[sc]e)\s+categor(?:y|ies)|day\s+of\s+(?:the\s+)?week|time\s+of\s+(?:the\s+)?(?:day|year)|hours?\s+of\s+the\s+day|"
    r"month\s+of\s+the\s+year|calendar\s+months?|d[ií]a\s+de\s+la\s+semana)\b", re.IGNORECASE)
_MEASURE = re.compile(
    r"\b(?:per\s*capita|per\s+(?:100,?000|100k|resident|person|head|(?:million\s+)?(?:subway\s+)?riders?|(?:100\s+)?complaints?)(?:\s+(?:residents|people|inhabitants|riders))?|"
    r"(?:crime|arrest|robbery|burglary|murder|assault)\s+rates?|arrests?\s+per\s+100\s+complaints|por\s+cada\s+[\d.,]+(?:\s+(?:habitantes|residentes))?|ridership|"
    r"(?:fewer|less|more|at\s+least)\s+than\s+[\d,]+\s+(?:residents|people|inhabitants))\b", re.IGNORECASE)
_SUBWAY = re.compile(r"\b(?:(?:in|on|inside|en)\s+(?:the\s+|el\s+)?)?(?:nyc\s+)?(?:subways?(?:\s+(?:system|stations?|trains?|crimes?|cars?|platforms?))?|trains?|metro|underground)\b", re.IGNORECASE)
_TOPN = re.compile(r"\b(?:top|bottom|first|the|which|what)\s+(?:\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)\b", re.IGNORECASE)
_ORDINAL = re.compile(r"\b(?:second|third|fourth|fifth|2nd|3rd|4th|5th)[\s-]+(?:most|fewest|highest|lowest|largest|worst|safest)\b", re.IGNORECASE)
_BORDER = re.compile(r"\b(?:adjacent|neighbou?r(?:s|ing)?|adjoin(?:s|ing)?|abut(?:s|ting)?|shar(?:e|es|ing)\s+(?:an?\s+)?(?:border|boundary|edge|line)s?|contiguous|border(?:s|ing)?|surround(?:s|ing)?|touch(?:es|ing)?|next\s+to|vecin[oa]s?|colindantes?)\b", re.IGNORECASE)
_COMPSTAT = re.compile(r"\bcompstat\b|\b(?:this|last|latest|current|past|most\s+recent)\s+week\b", re.IGNORECASE)
_AREA_WORD = re.compile(r"\b(?:nyc|new\s+york(?:\s+city)?|ny|(?:police\s+)?precincts?|boroughs?|neighbou?rhoods?|(?:city\s+)?council(?:\s+districts?)?|nueva\s+york|"
                        r"city[\s-]?wide|the\s+(?:whole\s+|entire\s+)?city|county)\b", re.IGNORECASE)
_SAFETY = re.compile(r"\b(?:safe(?:r|st)?|unsafe|dangerous|segur[oa]s?|insegur[oa]s?|peligros[oa]s?)\b", re.IGNORECASE)
_WHERE = _w("north south east west northern southern eastern western northeast northwest southeast southwest upper lower uptown downtown midtown waterfront side sides corner edge "
            "center central inner outer sector norte sur este oeste mitad half most part parts much rest block blocks tip end")
_CAP = re.compile(r"^[A-ZÁÉÍÓÚÑ]")


@dataclass
class Account:
    """What became of the words that are not ordinary wording."""

    supported: list[str] = field(default_factory=list)
    ambiguous: list[str] = field(default_factory=list)
    toks: list = field(default_factory=list)  # every word, with what the readers made of it
    strict: frozenset = frozenset()  # the words standing where a limit stands, ordinary ones included


@dataclass
class _Tok:
    text: str
    a: int
    b: int
    tag: str  # known | noun | tie | not | aux | plain | unknown | stop


def _type_words() -> re.Pattern:
    words = sorted({*semantic.CRIME_TYPE_WORDS, *(t.lower() for t in semantic.CRIME_TYPES)}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in words) + r")(?!less|like|wide)\w*", re.IGNORECASE)


_TYPES = _type_words()
_LAW = re.compile(r"\b(?:felon\w*|misdemeanou?rs?|violations?|violent|violence|property|violent[oa]s?|delitos\s+graves)\b", re.IGNORECASE)


def _fuzzy(word: str) -> bool:
    from nyc_crime_rag.resolve import crime_types_in_text

    return len(word) >= 5 and bool(crime_types_in_text(word))


def _tag(text: str, known: Iterable[tuple[int, int]], nouns: Iterable[tuple[int, int]]) -> list[_Tok]:
    known, nouns = list(known), list(nouns)
    out: list[_Tok] = []
    for m in _WORD.finditer(text):
        a, b, w = m.start(), m.end(), m[0]
        low = w.lower().replace("’", "'")
        if any(x < b and a < y for x, y in nouns):
            tag = "noun"
        elif any(x < b and a < y for x, y in known):
            tag = "known"
        elif not re.match(r"[\w$]", w):
            tag = "plain" if w in "-'\"“”‘’()&/%*#" else "stop"
        elif low in _NOT or low.endswith("n't"):
            tag = "not"
        elif low in _TIES:
            tag = "tie"
        elif low in _AUX:
            tag = "aux"
        elif low in _SITUATED:
            tag = "situated"
        elif low in _ORDINARY_ALL or (low.endswith("'s") and low[:-2] in _ORDINARY_ALL) or len(low) == 1 and not low.isdigit():
            tag = "plain"
        elif _fuzzy(low):
            tag = "noun"
        else:
            tag = "unknown"
        out.append(_Tok(w, a, b, tag))
    return out


def account(message: str, *, known: Iterable[tuple[int, int]] = (), names: Iterable[str] = (), has_types: bool = False,
            graph: bool = False, counted: Iterable[tuple[int, int]] = (), limits: Iterable[tuple[int, int]] = ()) -> Account:
    """Reads `message`. `known`: where the dates, ages and other limits already read stand.
    `names`: places and buildings the plan holds. `has_types`: the plan names a crime type or another
    set of records, so an unknown counted noun ("muggings") was understood by the planner.
    `counted`, `limits`: phrases that meaning.py read against the plan, as the thing counted or as a limit."""
    text = message
    spans = list(known)
    nouns = [*(m.span() for rx in (NOUN, _TYPES) for m in rx.finditer(text)), *counted]
    f = scope.find(text)
    cuts = [(m.start, m.end) for m in (*f.cut, *f.swapped)]  # the plan leaves these areas out
    spans += [(m.start, m.end) for m in (*f.areas, *f.cut, *f.swapped, *f.beside, *f.regions, *f.landmarks)]
    for rx in (_LAW, semantic._COMPLETED, semantic._SEX, _BREAKDOWN, _MEASURE, _SUBWAY, _TOPN, _ORDINAL, _COMPSTAT, _AREA_WORD, _SAFETY, *_TALK,
               *((_BORDER,) if graph else ())):
        spans += [m.span() for m in rx.finditer(text)]
    for n in names:  # a place the plan holds, as written or nearly so
        words = {w for w in scope.norm(n).split() if w not in ("the", "of", "in", "and")}
        spans += [m.span() for m in re.finditer(r"[^\W_]+(?:['’]s)?", text)
                  if (w := scope.norm(m[0])) and (w in words or (len(w) > 4 and any(scope.close(w, x) for x in words)))]
    toks = _tag(text, spans, nouns)
    found: list[tuple[int, int]] = meaning.narrowed(toks, text)
    if first := meaning.head(toks):
        found.append(first)
    for a, b in limits:
        inside = [i for i, t in enumerate(toks) if a <= t.a < b]
        found.append((inside[0], inside[-1]))
    subject = any(t.tag == "noun" for t in toks)
    for i, t in enumerate(toks):
        if t.tag == "not":
            if any(0 <= a - t.b < 40 for a, _ in cuts) or any(a <= t.a < b for a, b in spans):
                continue
            if (hit := _negates(toks, i)) is not None:
                found.append((i, hit))
            continue
        if _clause(toks, i):
            found.append((i + 1, min(i + 3, len(toks) - 1)))
            continue
        if t.tag == "noun" and i > 2 and toks[i - 1].text.lower() in ("over", "about") and toks[i - 2].tag == "aux" and any(x.tag == "noun" for x in toks[:i - 2]):
            found.append((i - 1, i))  # "how many murders were over drugs"
            continue
        if t.tag == "situated":
            if _situates(toks, i):
                found.append((i, i))
            continue
        if t.tag != "unknown" and not (t.tag in ("plain", "tie") and t.text.lower() in _WHERE and _beside_area(toks, i, text)):
            continue
        if _limits(toks, i, subject, has_types):
            found.append((i, i))
    return Account(supported=[t.text for t in toks if t.tag == "known"], ambiguous=_phrases(toks, found, text), toks=toks,
                   strict=_strict(toks, text, has_types))


def _strict(toks: list[_Tok], text: str, has_types: bool) -> frozenset[int]:
    """The words that stand where a limit stands, when no word outside the closed frame of a question
    (constraints.py) is taken for harmless: ordinary words are read as unknown ones."""
    from nyc_crime_rag import constraints

    bare = [_Tok(t.text, t.a, t.b, "unknown") if constraints.weak(t) else t for t in toks]
    subject = any(t.tag == "noun" for t in bare)
    out = {i for i, t in enumerate(bare) if t.tag == "unknown" and _limits(bare, i, subject, has_types)}
    for i, t in enumerate(bare):
        if t.tag == "not" and (hit := _negates(bare, i)) is not None:
            out |= set(range(i, hit + 1))
        if _clause(bare, i):
            out |= set(range(i + 1, min(i + 4, len(bare))))
    for a, b in (*meaning.narrowed(bare, text), *filter(None, [meaning.head(bare)])):
        out |= set(range(a, b + 1))
    return frozenset(out)


_BEFALL = re.compile(r"(?:happen(?:ed|s|ing)?|occurr?(?:ed|s|ing)?|done|inflicted|committed)", re.IGNORECASE)
_PLAIN_CLAUSE = _w("happened happen occurred occur took take reported recorded filed registered logged were was are is be been have had has get got the a an you i we they there nypd police people can could would do did does counted count")


def _clause(toks: list[_Tok], i: int) -> bool:
    """"robberies that made the news": a clause of its own says which ones, in ordinary words."""
    low = toks[i].text.lower()
    if not 0 < i < len(toks) - 1 or not _counted_before(toks, i):
        return False
    j = i + 1
    nxt = toks[j].text.lower()
    if low in ("that", "which", "who"):
        while j < len(toks) - 1 and (toks[j].tag == "aux" or toks[j].text.lower() in ("later", "then", "also", "ever", "actually")):
            j += 1  # "that were later withdrawn"
        nxt = toks[j].text.lower()
        if nxt == "took":
            return j + 1 < len(toks) and toks[j + 1].text.lower() != "place"
        return toks[j].tag in ("plain", "situated", "unknown") and nxt[:1].isalpha() and nxt not in _PLAIN_CLAUSE
    if low in ("where", "when", "while"):  # "where the suspect ran"
        while j < len(toks) - 1 and toks[j].text.lower() in _DET:
            j += 1
        return toks[j].text.lower() in _PEOPLE
    if low in _ACTED and toks[i].tag in ("plain", "situated"):  # "robberies in Brooklyn in 2024 led to prison"
        return nxt in ("to", "the", "a", "an", "over", "more", "less", "into")
    return False


_PEOPLE = _w("suspect suspects victim victims he she they someone somebody nobody police officer officers people")
_ACTED = _w("went led made took ended resulted ran cost lasted involved used caught turned")


def _counted_before(toks: list[_Tok], i: int) -> bool:
    """Is the thing counted before `i`, with only its places, dates and small words in between?"""
    j = i - 1
    while j >= 0 and (toks[j].tag in ("known", "aux") or toks[j].text.lower() in _DET or toks[j].text.lower() in ("in", "on", "during", "for", "from", "since", "between", "to", "and", "of", "at", "near", "city", "nyc", "en")):
        j -= 1
    return j >= 0 and toks[j].tag == "noun"


def _situates(toks: list[_Tok], i: int) -> bool:
    """Does an everyday word stand where a limit stands: right before the counted noun, or tied to it?"""
    j = i + 1
    while j < len(toks) and (toks[j].tag in ("situated", "unknown", "known") or toks[j].text == "-") and j - i < 4:
        j += 1
    if j < len(toks) and toks[j].tag == "noun" and toks[j].a - toks[i].b < 25 and toks[i].text.lower() not in ("work", "working", "stand", "single", "big", "small", "good", "bad", "long", "hard", "quick", "fast", "little",
                                                                                                            "police", "someone", "somebody", "anybody", "nobody", "public", "unique", "buy", "living", "early", "visit", "home", "fun", "class", "government"):
        return i == 0 or toks[i - 1].text.lower() not in ("my", "our", "for", "as")
    if toks[i].text.lower() in ("home", "public", "police") and i + 1 < len(toks) and toks[i + 1].tag == "noun" and toks[i].text.lower() == "home":
        return True
    if i and toks[i - 1].tag == "known" and toks[i].text.lower() in ("entrance", "entrances", "exit", "exits", "platform"):
        return True
    if i > 1 and (toks[i - 1].tag == "noun" or toks[i - 1].tag == "known" and toks[i - 1].text.islower()) and toks[i - 2].text.lower() in ("for", "over", "with", "by") and any(x.tag == "noun" for x in toks[max(0, i - 6):i - 2]):
        return True  # "robberies for drug money"
    if i > 2 and toks[i - 1].text.lower() == "for" and toks[i - 2].tag == "aux" and any(x.tag == "noun" for x in toks[:i - 2]):
        return True  # "how many murders were for money"
    if i + 1 < len(toks) and toks[i + 1].text.lower() in ("one", "ones") and any(x.tag == "noun" for x in toks[:i]):
        return True  # "new robberies against reopened ones"
    # back to a tying word, over the words that may stand between: "on his own wife", "when it was raining"
    j = i - 1
    while j >= 0 and (toks[j].tag in ("aux", "situated", "unknown", "not") or toks[j].text.lower() in _DET or toks[j].text.lower() in _PRONOUN or toks[j].text in "-'’"
                      or toks[j].tag == "plain" and j == i - 1):
        if toks[j].tag == "stop":
            return False
        j -= 1
    if j < 0:
        return False
    whoever = toks[i].text.lower() in ("police", "government", "someone", "somebody", "anybody", "nobody")  # "did the police take", "was someone robbed"
    if toks[j].tag == "tie" or not whoever and toks[j].tag == "noun" and any(x.tag == "aux" for x in toks[j + 1:i]):
        k = j if toks[j].tag == "noun" else j - 1
        # what is tied must be the thing counted, a few words back at most ("robberies reported at work")
        return any(x.tag == "noun" for x in toks[max(0, k - 5):k + 1]) and not any(x.tag == "stop" for x in toks[max(0, k - 5):j])
    return False


def _beside_area(toks: list[_Tok], i: int, text: str) -> bool:
    """"norte de Manhattan", "Manhattan south of", "most of Queens": the word cuts an area."""
    low = toks[i].text.lower()
    nxt = [t for t in toks[i + 1:i + 5] if t.tag != "plain" or t.text.lower() not in _DET]
    if nxt and nxt[0].text.lower() in ("of", "de", "del") and len(nxt) > 1 and nxt[1].tag == "known" and scope.find(nxt[1].text).areas:
        return True
    if low in ("most", "part", "parts", "much", "rest", "end", "half", "center"):
        return False
    prev = toks[i - 1] if i else None
    return bool(prev and prev.tag == "known" and scope.find(prev.text).areas and re.match(r"^['’]?s?\s+$", text[prev.b:toks[i].a]))


def _negates(toks: list[_Tok], i: int) -> int | None:
    """The last word of what a negation leaves out, or None when it leaves nothing out."""
    low = toks[i].text.lower().replace("’", "'")
    if low.endswith("n't") and (i == 0 or not any(t.text.lower() in ("that", "who", "which", "do") for t in toks[max(0, i - 2):i])
                                ) and low != "don't":
        return None  # "Didn't robberies fall?"
    if low == "but" and not (i + 1 < len(toks) and toks[i + 1].tag == "not"):
        return None
    for j in range(i + 1, min(i + 6, len(toks))):
        t = toks[j]
        if t.tag == "stop":
            return None
        if t.tag in ("noun", "known", "unknown"):
            return j
        if low == "no" and t.tag == "aux":
            return None  # Spanish "no hubo"
    return None


def _limits(toks: list[_Tok], i: int, subject: bool, has_types: bool) -> bool:
    """Does the unknown word at `i` narrow what is counted?"""
    t = toks[i]
    # right before the counted noun: "gun robberies", "first-degree attempted murders"
    j = i + 1
    while j < len(toks) and (toks[j].tag in ("unknown", "known") or toks[j].text in "-/&" or toks[j].text.lower() == "and"
                             ) and j - i < 5:
        j += 1
    if j < len(toks) and toks[j].tag == "noun" and toks[j - 1].text.lower() != "and":
        verb = i > 0 and toks[i - 1].tag in ("aux",) and re.search(r"(?:e|ed|ing)$", t.text)
        if not verb:
            return True
    # after a word that ties it to the count: "of delivery workers", "that involved a cell phone"
    j = i - 1
    while j >= 0 and (toks[j].tag in ("unknown", "aux", "not") or toks[j].text.lower() in _DET or toks[j].text in "-'’\"“”$%"
                      or len(toks[j].text) == 1 and toks[j].text.isalpha() or toks[j].text.lower() in _ORDINARY_ALL and toks[j].tag == "plain" and j == i - 1):
        if toks[j].tag == "stop":
            return False
        j -= 1
    if j >= 0 and toks[j].tag == "tie":
        return True
    if j > 0 and toks[j].text.lower() == "to" and _BEFALL.fullmatch(toks[j - 1].text):
        return True  # "robberies that happened to couriers"
    if j >= 0 and any(x.tag == "aux" for x in toks[j + 1:i]) and (toks[j].tag == "noun" or _counted_before(toks, j + 1)):
        return True  # "the robberies were random", "the robberies in 2023 were fake"
    # an area cut down: "Brooklyn waterfront"
    if i and toks[i - 1].tag == "known" and scope.find(toks[i - 1].text).areas and (
            _CAP.match(t.text) or t.text.lower() in _WHERE):
        return True
    if re.match(r"\$?\d", t.text):
        return j >= 0 and toks[j].tag in ("tie", "not")
    # "robberies that went to court": tied through a verb of its own
    for k in range(max(0, i - 6), i):
        if toks[k].text.lower() in ("that", "who", "which", "where", "while", "when") and k and any(x.tag == "noun" for x in toks[max(0, k - 2):k]) \
                and not any(x.tag in ("known", "stop") for x in toks[k + 1:i]):
            return True
    if i > 1 and (toks[i - 1].tag == "noun" or toks[i - 1].tag == "known" and toks[i - 1].text.islower()) and toks[i - 2].text.lower() in ("for", "over", "with", "by") and any(x.tag == "noun" for x in toks[max(0, i - 6):i - 2]):
        return True  # "robberies for drug proceeds"
    # "subway station entrances": part of a place
    if i and toks[i - 1].tag == "known" and _SUBWAY.fullmatch(toks[i - 1].text) and i + 1 < len(toks) and t.tag == "unknown":
        return True
    # the thing counted is itself unknown: "how many carjackings", "car break-ins" that a planner filed as burglary
    if not subject and has_types and i and any(re.search(r"\bhow\s+many\s+(?:\w+\s+)?$", x) for x in [" ".join(y.text for y in toks[max(0, i - 4):i]) + " "]):
        return True
    return not subject and not has_types


def _phrases(toks: list[_Tok], found: list[tuple[int, int]], text: str) -> list[str]:
    out: list[str] = []
    last = -1
    for a, b in sorted(found):
        if a <= last:
            continue
        while b + 1 < len(toks) and (toks[b + 1].tag == "unknown" or toks[b + 1].text in "-'’"):
            b += 1
        while toks[b].text[:1].isupper() and b + 1 < len(toks) and toks[b + 1].text[:1].isupper() and toks[b + 1].tag in ("plain", "known", "tie") \
                and text[toks[b].b:toks[b + 1].a] == " ":
            b += 1  # "West Side", "Jersey City"
        if toks[a].tag != "not":
            k = b + 1
            while k < len(toks) and toks[k].tag == "noun" and k - b < 3 and toks[b].tag == "unknown":
                b, k = k, k + 1
        out.append(re.sub(r"\s+", " ", text[toks[a].a:toks[b].b]).strip()[:60])
        last = b
    return list(dict.fromkeys(out))
