"""Assemble Vega-Lite specs in code from the LLM's chart *encoding* and the real result rows.

The LLM only decides whether a chart helps and names the columns for x / y / color. It never
writes the spec or the data, so it cannot fabricate numbers. Anything that doesn't match the
actual columns drops the chart rather than rendering something wrong.
"""

from __future__ import annotations

import re

MARKS = {"bar", "line", "area", "point", "arc", "rect"}
TYPES = {"quantitative", "temporal", "ordinal", "nominal"}
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
MAX_POINTS = 1000
PALETTE = ["#dc2626", "#f59e0b", "#16a34a", "#3b82f6", "#a855f7", "#ec4899", "#14b8a6",
           "#f97316", "#84cc16", "#64748b"]  # red first: the dashboard's brand colour


PERIODS = ("month", "hour", "year", "day_of_week")


def _infer_type(rows: list[dict], field: str) -> str:
    values = [r.get(field) for r in rows if r.get(field) is not None]
    if not values:
        return "nominal"
    if all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return "quantitative"
    if all(isinstance(v, str) and _ISO_DATE.match(v) for v in values):
        return "temporal"
    return "nominal"


def chart_title(encoding: dict, columns: list[str]) -> str:
    """"Complaints by borough", from the columns: a title a model wrote has nothing to check it."""
    x, y = encoding.get("x"), encoding.get("y")
    return f"{y} by {x}".replace("_", " ").capitalize() if x in columns and y in columns else ""


def build_chart(encoding: dict | None, columns: list[str], rows: list[dict]) -> dict | None:
    if not encoding or not rows or len(rows) < 2 or len(rows) > MAX_POINTS:
        return None
    mark = encoding.get("mark")
    x, y, color = encoding.get("x"), encoding.get("y"), encoding.get("color")
    if mark not in MARKS or x not in columns or y not in columns:
        return None
    if color is not None and color not in columns:
        color = None
    if _infer_type(rows, y) != "quantitative" and not encoding.get("bin"):
        return None

    x_type = encoding.get("x_type") if encoding.get("x_type") in TYPES else _infer_type(rows, x)
    if x in PERIODS and x_type == "quantitative":
        x_type = "ordinal"  # discrete periods read better as categories
    title = str(encoding.get("title") or "")[:120]

    if mark == "arc":  # pie: theta = y, colour = x
        enc = {"theta": {"field": y, "type": "quantitative"},
               "color": {"field": x, "type": "nominal", "scale": {"range": PALETTE}},
               "tooltip": [{"field": x}, {"field": y, "format": ","}]}
    else:
        x_enc: dict = {"field": x, "type": x_type, "title": x.replace("_", " ")}
        if encoding.get("bin") and x_type == "quantitative":
            x_enc["bin"] = True
            y_enc = {"aggregate": "count", "type": "quantitative", "title": "count"}
        else:
            y_enc = {"field": y, "type": "quantitative", "title": y.replace("_", " ")}
        # Rankings read largest first. The model sometimes calls a list of names "ordinal",
        # which would keep them alphabetical; only real periods keep their own order.
        named = all(isinstance(r.get(x), str) for r in rows)
        if mark == "bar" and not color and x not in PERIODS and (
                x_type == "nominal" or (x_type == "ordinal" and named)):
            x_enc["sort"] = "-y"
        if x in PERIODS and x_type in ("ordinal", "nominal"):
            x_enc["axis"] = {"labelAngle": 0}
        if x == "month" and x_type == "ordinal" and all(
                isinstance(r.get("month"), int) and 1 <= r["month"] <= 12 for r in rows):
            x_enc.setdefault("axis", {})["labelExpr"] = (
                "['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']"
                "[datum.value - 1]")
        if x == "day_of_week":
            x_enc["sort"] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                             "Saturday", "Sunday"]
        enc = {"x": x_enc, "y": y_enc, "tooltip": [{"field": c} for c in columns]}
        if color:
            enc["color"] = {"field": color, "type": "nominal", "scale": {"range": PALETTE}}
        else:
            enc["color"] = {"value": PALETTE[0]}

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "title": title,
        "width": "container",
        "height": 300,
        "data": {"values": rows},
        "mark": {"type": mark, "tooltip": True, **({"point": True} if mark == "line" else {})},
        "encoding": enc,
    }
