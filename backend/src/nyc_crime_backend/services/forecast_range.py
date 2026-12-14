"""Turns a point forecast into its 80% likely range, given the spread ml/intervals.py measured.
Kept apart from the ML code so the web service doesn't import mlflow and pandas for it."""

MIN_SCALE = 0.5  # sqrt floor, so a forecast of ~0 still allows a complaint or two


def city_range(predicted: float, q_low: float, q_high: float) -> tuple[float, float]:
    """City totals: q_low/q_high are quantiles of actual / forecast."""
    return predicted * q_low, predicted * q_high


def area_range(predicted: float, q_low: float, q_high: float) -> tuple[float, float]:
    """One area: q_low/q_high are quantiles of (actual - forecast) / sqrt(forecast)."""
    scale = max(predicted, MIN_SCALE) ** 0.5
    return max(predicted + q_low * scale, 0.0), predicted + q_high * scale
