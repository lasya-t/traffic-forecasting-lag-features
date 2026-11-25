"""Lag and window features for a forecast made `min_lag` hours ahead.

For a day-ahead forecast (made at midnight for the next 24 hours) the most recent value you can know is
24 hours old, so every lag and window must start at `min_lag` or later. `leaky=True` reproduces the common
mistake of a rolling mean that includes the current hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from traffic.data import game_nights

LAGS = [1, 2, 3, 24, 48, 168, 336]


def make_features(df: pd.DataFrame, min_lag: int = 24, leaky: bool = False,
                  with_events: bool = True) -> pd.DataFrame:
    df = df.sort_values(["site", "ts"]).reset_index(drop=True)
    g = df.groupby("site", sort=False).gb
    out = df[["site", "kind", "ts", "gb"]].copy()
    for lag in [lag for lag in LAGS if lag >= min_lag]:
        out[f"lag_{lag}"] = g.shift(lag)
    # mean of the 6 most recent known hours; the leaky version forgets the shift and includes hour t
    out["mean_6h"] = g.transform(lambda s: s.rolling(6).mean()) if leaky else \
        g.transform(lambda s: s.shift(min_lag).rolling(6).mean())
    # same hour of day over the last 4 weeks (starting no later than min_lag hours back)
    first_daily_lag = 24 * int(np.ceil(min_lag / 24))
    same_hour = [g.shift(first_daily_lag + 24 * k) for k in range(28)]
    out["same_hour_mean_28d"] = pd.concat(same_hour, axis=1).mean(axis=1)
    out["hour"] = out.ts.dt.hour
    out["dow"] = out.ts.dt.weekday
    out["is_weekend"] = (out.dow >= 5).astype(int)
    if with_events:  # the fixture list is published in advance, so this is known at forecast time
        night = out.ts.dt.normalize().isin(game_nights()) & out.hour.between(18, 22)
        out["game_night_hour"] = (night & (out.site == "S00")).astype(int)
    out["site"] = out.site.astype("category")
    out["kind"] = out.kind.astype("category")
    return out


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return [c for c in feat.columns if c not in ("ts", "gb")]
