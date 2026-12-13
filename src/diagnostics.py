"""How predictable is a monthly expense series at all?

If month totals are essentially random around a constant average, no model can
beat the "oracle" error below: even a model that knew the true long-run average
would be wrong by this much every month. This gives the report an evidence-based
answer to "why is the error not under 10%?" instead of an excuse.
"""
import numpy as np
import pandas as pd


def noise_floor(monthly, horizons=(1, 3, 6, 12)):
    """Return predictability facts about a monthly expense series.

    oracle_mae_pct: MAE as % of the mean if you predicted the series' own mean
                    every month (a lower bound for a no-pattern series).
    lag1_autocorr / lag12_autocorr: do last month / last year's month predict this one?
    horizon_floor:  the same oracle error when predicting the SUM of h months.
    """
    monthly = pd.Series(monthly, dtype=float).dropna()
    if len(monthly) < 6:
        raise ValueError("Need at least 6 months to measure predictability.")
    mean = float(monthly.mean())
    oracle = float((monthly - mean).abs().mean())
    result = {
        "months": int(len(monthly)),
        "mean": mean,
        "std": float(monthly.std()),
        "cv_pct": float(monthly.std() / mean * 100),
        "lag1_autocorr": float(monthly.autocorr(1)),
        "lag12_autocorr": float(monthly.autocorr(12)) if len(monthly) > 13 else float("nan"),
        "oracle_mae": oracle,
        "oracle_mae_pct": oracle / mean * 100,
    }
    floor = {}
    for h in horizons:
        sums = monthly.rolling(h).sum().dropna()
        if len(sums) >= 3:
            floor[h] = float((sums - sums.mean()).abs().mean() / sums.mean() * 100)
    result["horizon_floor"] = floor
    if result["oracle_mae_pct"] <= 10:
        result["verdict"] = ("Monthly totals are stable enough that an error under 10% "
                             "is realistic.")
    elif abs(result["lag1_autocorr"]) < 0.3:
        result["verdict"] = ("Monthly totals look like random noise around an average "
                             "(no month-to-month memory), so even a perfect model "
                             "would stay above 10% error for one-month forecasts.")
    else:
        result["verdict"] = ("Monthly totals vary a lot but show some memory; models may "
                             "help, though 10% may still be out of reach.")
    return result