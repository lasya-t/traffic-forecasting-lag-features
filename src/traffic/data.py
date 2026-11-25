"""Synthetic hourly data traffic (GB) for 30 cell sites over 26 weeks.

Each site has its own level and mix of patterns:
  - daily curve: low overnight, a commute bump, an evening peak
  - business sites are busy on weekdays, residential sites in evenings and weekends
  - a stadium site gets big spikes on scheduled game nights (known in advance)
  - slow growth and a few maintenance windows where traffic drops to near zero
  - noise in two parts: persistent shocks that last hours (weather, an incident nearby), modelled as an
    hourly AR(1) on the log scale, plus independent hour-to-hour noise
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = "2024-03-04"  # a Monday
WEEKS = 26


def game_nights() -> pd.DatetimeIndex:
    days = pd.date_range(START, periods=WEEKS * 7, freq="D")
    return days[(days.weekday.isin([2, 5])) & (np.arange(len(days)) % 3 != 0)]


def make_traffic(n_sites: int = 30, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(START, periods=WEEKS * 7 * 24, freq="h")
    hour, dow = ts.hour.to_numpy(), ts.weekday.to_numpy()
    t = np.arange(len(ts)) / len(ts)
    base_curve = (0.25 + 0.35 * np.exp(-((hour - 8.5) / 1.5) ** 2) + 0.55 * np.exp(-((hour - 20) / 2.5) ** 2)
                  + 0.25 * ((hour >= 10) & (hour <= 17)))
    games = game_nights()
    frames = []
    for s in range(n_sites):
        kind = ["business", "residential", "mixed"][s % 3] if s != 0 else "stadium"
        level = rng.uniform(20, 120)
        if kind == "business":
            shape = base_curve * np.where(dow < 5, 1.25, 0.6) + 0.4 * ((hour >= 9) & (hour <= 17)) * (dow < 5)
        elif kind == "residential":
            shape = base_curve * np.where(dow < 5, 0.95, 1.25) + 0.2 * (hour >= 19)
        else:
            shape = base_curve
        y = level * shape * (1 + 0.25 * t)
        if kind == "stadium":
            night = pd.DatetimeIndex(ts.normalize()).isin(games) & (hour >= 18) & (hour <= 22)
            y = np.where(night, y * 3.5, y)
        shock = np.zeros(len(ts))
        eps = rng.normal(0, 0.05, len(ts))
        for i in range(1, len(ts)):
            shock[i] = 0.93 * shock[i - 1] + eps[i]
        y = y * np.exp(shock) * rng.lognormal(0, 0.05, len(ts))
        for _ in range(2):  # maintenance windows: 3 hours near zero
            k = rng.integers(24 * 14, len(ts) - 24 * 14)
            y[k:k + 3] *= 0.05
        frames.append(pd.DataFrame({"site": f"S{s:02d}", "kind": kind, "ts": ts, "gb": y.round(3)}))
    return pd.concat(frames, ignore_index=True)
