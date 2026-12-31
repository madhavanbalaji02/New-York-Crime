"""Replies with no figures, written by code: greetings, off-topic questions, definitions and
questions back.

A model used to write these with nothing to check them against, so whatever it wrote, in any
encoding, reached the page. Every word here is either in this file or in the published glossary.
"""

from __future__ import annotations

import re


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


GREETING = {
    "en": ("Hi! I answer questions about reported crime in New York City, from 2006 to {through}: counts, trends, rankings and "
           "rates by crime type, borough, precinct or neighborhood, plus arrests, shootings and crime forecasts. "
           "For example: \"How many robberies were there in Brooklyn in 2024?\""),
    "es": ("¡Hola! Respondo preguntas sobre delitos denunciados en la ciudad de Nueva York, desde 2006 hasta el {through}: cifras, "
           "tendencias y tasas por tipo de delito, borough, comisaría o barrio, además de arrestos, tiroteos y pronósticos. "
           "Por ejemplo: \"¿Cuántos robos hubo en Brooklyn en 2024?\""),
}
OFF_TOPIC = {
    "en": ("I can't help with that one. I answer questions about reported crime in New York City, from 2006 to {through}, and "
           "about crime forecasts. For example: \"Which precinct had the most burglaries last year?\""),
    "es": ("No puedo ayudar con eso. Respondo preguntas sobre delitos denunciados en la ciudad de Nueva York, desde 2006 hasta el "
           "{through}, y sobre pronósticos. Por ejemplo: \"¿Qué comisaría tuvo más robos el año pasado?\""),
}
NO_DEFINITION = {
    "en": ("I don't have an entry about that in this site's glossary. I can explain where the data comes from, crime types and "
           "categories, how areas and rates work, arrests, shootings, CompStat and the forecasts."),
    "es": ("No tengo una entrada sobre eso en el glosario de este sitio. Puedo explicar de dónde vienen los datos, los tipos y "
           "categorías de delito, las zonas, las tasas, los arrestos, los tiroteos, CompStat y los pronósticos."),
}
QUESTION = {
    "en": "Could you say a little more about what you'd like to know? For example, name the crime, the area or the dates.",
    "es": "¿Podría decir un poco más sobre lo que quiere saber? Por ejemplo, el delito, la zona o las fechas.",
}
_GLOSSARY_ES = "Del glosario de este sitio, que está en inglés:"
_COMMON = _w("""
about are can crime crimes data definition define definitions difference does explain from have how mean means meant nyc nypd city york new number record records report reported tell that the this
use used what when where which who why with word work works you your and for between site count counted counts not
qué que significa cómo como definición diferencia entre los las del datos delito delitos una un es son cuál
""")


def _stems(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]{3,}", text.lower())
    return {re.sub(r"(?:ies|es|s|y)$", "", w) for w in words if w not in _COMMON}


def _lang(language: str) -> str:
    return "es" if language == "es" else "en"


def greeting(language: str, through: str) -> str:
    return GREETING[_lang(language)].format(through=through)


def off_topic(language: str, through: str) -> str:
    return OFF_TOPIC[_lang(language)].format(through=through)


def question(language: str) -> str:
    return QUESTION[_lang(language)]


def definition(message: str, entries: list[dict], language: str) -> str:
    """The glossary entries that share the question's own words, as published; the closest first."""
    asked = _stems(message)
    ranked = []
    for i, e in enumerate(entries):
        title, body = _stems(str(e.get("title") or "")), _stems(str(e.get("text") or ""))
        score = 3 * len(asked & title) + len(asked & body)
        if score and e.get("text"):
            ranked.append((-score, i, e))
    ranked.sort(key=lambda r: r[:2])
    if not ranked:
        return NO_DEFINITION[_lang(language)]
    best = [e for s, _, e in ranked if s == ranked[0][0]][:2]
    parts = [f"**{e['title']}**\n\n{e['text']}" if e.get("title") else str(e["text"]) for e in best]
    return "\n\n".join(([_GLOSSARY_ES] if _lang(language) == "es" else []) + parts)


def named(name: str, message: str) -> str:
    """A place or crime name for a reply: only as the person wrote it, never a planner's own words."""
    low = re.sub(r"\W+", " ", message.lower())
    word = re.sub(r"\W+", " ", name.lower()).strip()
    return f'"{name}"' if word and word in low else "that name"
