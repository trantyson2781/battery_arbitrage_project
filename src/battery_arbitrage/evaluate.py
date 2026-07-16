"""Forecast and economic metrics.

Two reporting rules this module enforces, both of which the original violated:

1. **Never report MAE alone.** Report skill against the best naive baseline.
   A raw MAE has no scale without knowing what doing nothing costs.
2. **Never compare MAE across months.** The original implicitly read $6.61
   (Jul-23), $5.72 (Jul-24) and $4.01 (Dec-24) as improvement. They are
   different volatility regimes -- December's LMP range at this node is
   [-2, 237] against July 2024's [-9, 934]. A lower MAE in a calmer month is
   not a better model. `normalized_mae` divides by the month's own price
   standard deviation so the numbers become comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def normalized_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """MAE as a fraction of the period's own price volatility.

    Makes errors comparable across months with different price regimes.
    """
    sigma = float(np.std(np.asarray(actual)))
    if sigma == 0:
        return float("nan")
    return mae(actual, predicted) / sigma


def skill_score(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> float:
    """Fractional MAE reduction versus a baseline forecast.

    1.0 is perfect, 0.0 means "no better than the baseline", negative means
    actively worse than the naive forecast.
    """
    baseline_mae = mae(actual, baseline)
    if baseline_mae == 0:
        return float("nan")
    return 1.0 - mae(actual, predicted) / baseline_mae


def forecast_report(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    baseline_name: str,
) -> pd.DataFrame:
    """Compare forecasters on identical data, with skill against one baseline."""
    if baseline_name not in predictions:
        raise KeyError(f"baseline {baseline_name!r} not among {sorted(predictions)}")

    baseline = predictions[baseline_name]
    rows = [
        {
            "model": name,
            "MAE ($/MWh)": mae(actual, pred),
            "RMSE ($/MWh)": rmse(actual, pred),
            "MAE / sigma": normalized_mae(actual, pred),
            f"Skill vs {baseline_name}": skill_score(actual, pred, baseline),
        }
        for name, pred in predictions.items()
    ]
    return pd.DataFrame(rows).sort_values("MAE ($/MWh)", ignore_index=True)


def economic_report(profits: dict[str, float], oracle_profit: float) -> pd.DataFrame:
    """Express each strategy's profit as a share of what was actually available."""
    if oracle_profit <= 0:
        raise ValueError(f"oracle profit must be positive, got {oracle_profit}")

    rows = [
        {
            "strategy": name,
            "profit ($)": profit,
            "% of oracle": 100.0 * profit / oracle_profit,
        }
        for name, profit in profits.items()
    ]
    return pd.DataFrame(rows).sort_values("profit ($)", ascending=False, ignore_index=True)
