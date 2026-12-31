"""The forecast answer, written by code from the typed forecast rows.

A forecast answer is numbers, and every one of them is already typed: each row's date, point
forecast and likely-range bounds, its training-data cutoff (the snapshot batch's process date,
kept out of the table) and, from those, its horizon. So the answer is assembled here instead of
by the answer model, and checked by the same claim validator as a written answer: one claim per
figure (`evidence.cell_claim`), every other number bound to a typed fact.

What it always says:
- every row asked for, with date, point forecast and, where the source has them, the lower and
  upper bound (never "see the table" for a short forecast). Every figure needs its own claim
  and the validator accepts at most claims.MAX_CLAIMS per answer, so a longer result lists as
  many rows as that allows (13 days with a range, 40 without) and says how many there are;
- that the range is per day (10th to 90th percentile, an 80% range) and that daily bounds are
  never added into a range for several days (no statistically valid multi-day range exists);
- the training-data cutoff and horizon from the rows, or "not available";
- that the values are expected counts of reported complaints, not observed crimes, crime
  probabilities, personal-risk estimates or safety ratings.

Model name, version and issue time are not stated here: only the forecast ledger records them,
and the lineage section (quant.lineage_lines) quotes them when they are asked for.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

from nyc_crime_rag import claims as claim_rules
from nyc_crime_rag import evidence

POINT_COLUMNS = ("predicted", "predicted_crimes")
INTERVAL_TEXT = ("Each day's likely range runs from the 10th to the 90th percentile of that "
                 "day's forecast (an 80% range).")
MULTI_DAY_TEXT = ("The ranges are for single days: the daily lower and upper bounds cannot be "
                  "added up to give a range for the whole period, and a statistically valid "
                  "multi-day range is not available.")
NO_RANGE_TEXT = "These forecasts have no likely range."
ES = {
    "interval": "El rango probable de cada día va del percentil 10 al 90 del pronóstico de ese día (un rango del 80%).",
    "multi": "Los rangos son de un solo día: los límites diarios no se pueden sumar para dar un rango de todo el período, y no hay un rango de varios días estadísticamente válido.",
    "none": "Estos pronósticos no tienen rango probable.",
    "meaning": "Son cifras esperadas de denuncias, no delitos observados. No son probabilidades de delito, estimaciones de riesgo personal ni calificaciones de seguridad.",
    "user_explicit": "las fechas que pidió", "follow_up_preserved": "las fechas nombradas antes en esta conversación",
    "deterministic_default": "por defecto: los próximos 7 días; no se nombró un período",
    "days": ("lun", "mar", "mié", "jue", "vie", "sáb", "dom"),
}
MEANING_TEXT = ("These are expected counts of reported complaints, not observed crimes. They are "
                "not crime probabilities, personal-risk estimates or safety ratings.")
PERIOD_TEXT = {
    "user_explicit": "the dates you asked for",
    "follow_up_preserved": "the dates named earlier in this conversation",
    "deterministic_default": "default: the next 7 days; no period was named",
}


@dataclasses.dataclass
class Built:
    text: str
    claims: list[dict]
    chart: dict | None
    evidence: evidence.Evidence  # the packet plus the typed facts the text quotes


def _day(value) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _num(v) -> str:
    return f"{float(v):.1f}"


def compose(ev: evidence.Evidence, exact: list[dict], notes: list[str], es: bool = False) -> Built | None:
    """The code-built answer for a forecast result, or None when the rows are not a forecast
    this module knows how to write (then the written-answer path is used)."""
    point = next((c for c in POINT_COLUMNS if c in ev.columns), None)
    if point is None or not ev.rows or "date" not in ev.columns:
        return None
    bounds = "low" in ev.columns and "high" in ev.columns
    rows = ev.rows
    # One claim per figure, within the validator's cap (never raised for this answer).
    per_row = 3 if bounds else 1
    listed = rows[:claim_rules.MAX_CLAIMS // per_row]
    areas = list(dict.fromkeys(str(r.get("area")) for r in rows if r.get("area")))
    types = list(dict.fromkeys(str(r.get("crime_type")) for r in rows if r.get("crime_type")))
    days = sorted({d for d in (_day(r.get("date")) for r in rows) if d})
    if not days:
        return None
    def t(en: str, spanish: str) -> str:
        return spanish if es else en

    what = (f"reported {types[0]} complaints" if len(types) == 1 else
            "reported complaints by crime type" if types else "all reported complaints")
    if es:
        what = f"denuncias de {types[0]}" if len(types) == 1 else "denuncias por tipo de delito" if types else "todas las denuncias"
    where = "; ".join(areas) or t("New York City", "la ciudad de Nueva York")
    when = f"{days[0]}{t(' to ', ' a ')}{days[-1]}" if len(days) > 1 else f"{days[0]}"
    why = (ES if es else PERIOD_TEXT).get(ev.period_source or "")
    lines = [t(f"Forecast of {what} for {where}, {when}", f"Pronóstico de {what} para {where}, {when}") + (f" ({why})." if why else "."), ""]
    lines.append(t("Daily point forecast", "Pronóstico diario") + ((t(" and likely range (lower to upper bound):", " y rango probable (límite inferior a superior):"))
                                           if bounds else ":"))
    claims: list[dict] = []
    multi = len(areas) > 1 or len(types) > 1
    for i, r in enumerate(listed):
        d = _day(r.get("date"))
        label = f"{d.isoformat()} ({ES['days'][d.weekday()] if es else d.strftime('%a')})" if d else str(r.get("date"))
        if multi:
            label += ", " + ", ".join(str(r[c]) for c in ("area", "crime_type")
                                       if r.get(c) and (c != "area" or len(areas) > 1)
                                       and (c != "crime_type" or len(types) > 1))
        cells = [c for c in (point, "low", "high") if c in ev.columns
                 and isinstance(r.get(c), int | float) and not isinstance(r.get(c), bool)]
        if point not in cells:
            return None  # a row without its point forecast: not written by code
        text = f"- {label}: {_num(r[point])} {t('expected', 'esperadas')}"
        if bounds and "low" in cells and "high" in cells:
            text += t(f" (likely range {_num(r['low'])} to {_num(r['high'])})", f" (rango probable {_num(r['low'])} a {_num(r['high'])})")
        lines.append(text)
        claims += [evidence.cell_claim(ev, i, c) for c in cells]
    facts: dict = {"rows": len(rows), "listed": len(listed)}
    if len(rows) > len(listed):
        lines.append(t(f"(The first {len(listed)} of {len(rows)} forecast rows; the table has all of them.)",
                       f"(Las primeras {len(listed)} de {len(rows)} filas; la tabla las tiene todas.)"))
    lines.append("")
    if bounds:
        lines.append(t(INTERVAL_TEXT, ES["interval"]))
        if len(days) > 1:
            lines.append(t(MULTI_DAY_TEXT, ES["multi"]))
    else:
        lines.append(t(NO_RANGE_TEXT, ES["none"]))
    cutoffs = [_day((exact[i] if i < len(exact) else {}).get("cutoff")) for i in range(len(rows))]
    known = sorted({c for c in cutoffs if c})
    missing = sum(1 for c in cutoffs if c is None)
    if known and es:
        gaps = sorted({(_day(r.get("date")) - x).days for r, x in zip(rows, cutoffs, strict=True) if x and _day(r.get("date"))})
        lines.append("Datos de entrenamiento hasta: " + ", ".join(x.isoformat() for x in known) + "." + (f" No disponible para {missing} de las {len(rows)} filas." if missing else ""))
        lines.append(f"Horizonte del pronóstico: {gaps[0]}" + (f" a {gaps[-1]}" if len(gaps) > 1 else "") + " días después de esa fecha.")
        facts |= {"training_data_cutoff": [x.isoformat() for x in known], "horizon_days_after_cutoff": [gaps[0], gaps[-1]], "rows_without_cutoff": missing}
    elif known:
        lines.append(("Training-data cutoff: " if len(known) == 1 else "Training-data cutoffs: ")
                     + ", ".join(c.isoformat() for c in known)
                     + " (the forecasts were made from data through "
                     + ("that date)." if len(known) == 1 else "those dates).")
                     + (f" Not available for {missing} of the {len(rows)} rows." if missing
                        else ""))
        horizons = sorted({(_day(r.get("date")) - c).days for r, c in zip(rows, cutoffs,
                                                                          strict=True)
                           if c and _day(r.get("date"))})
        span = f"{horizons[0]} days" if len(horizons) == 1 else \
            f"{horizons[0]} to {horizons[-1]} days"
        lines.append(f"Forecast horizon: {span} after the training-data cutoff.")
        facts |= {"training_data_cutoff": [c.isoformat() for c in known],
                  "horizon_days_after_cutoff": [horizons[0], horizons[-1]],
                  "rows_without_cutoff": missing}
    else:
        lines.append(t("Training-data cutoff and forecast horizon: not available for these forecasts.",
                       "Fecha límite de los datos y horizonte del pronóstico: no disponibles para estos pronósticos."))
    lines.append(t(MEANING_TEXT, ES["meaning"]))
    lines += [t("Note: ", "Nota (en inglés): ") + n for n in notes]
    chart = None
    if len(rows) > 1:
        chart = {"mark": "line", "x": "date", "y": point,
                 "color": ("crime_type" if len(types) > 1 else "area" if len(areas) > 1
                           else None),
                 "title": t("Expected daily reported complaints (point forecast)", "Denuncias diarias esperadas (pronóstico)")}
    # The typed facts the text quotes, for its own check only (the written-answer path keeps
    # the packet as it was). The interval definition is a caveat: a percent figure may only
    # come from the question or the caveats.
    checked = dataclasses.replace(
        ev, extra={**ev.extra, "forecast_facts": facts},
        caveats=[*ev.caveats, t(INTERVAL_TEXT, ES["interval"])] if bounds else list(ev.caveats))
    return Built("\n".join(lines), claims, chart, checked)
