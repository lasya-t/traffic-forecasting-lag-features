"""Catch features that use information not available at forecast time.

For a forecast issued `min_lag` hours before hour t, nothing at or after t - min_lag + 1 may influence the
features of hour t. The audit scrambles exactly those values and reports every feature that changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit_features(df: pd.DataFrame, build, min_lag: int, n_checks: int = 20, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    site = df.site.iloc[0]
    one = df[df.site == site].sort_values("ts").reset_index(drop=True)
    base = build(one).set_index("ts")
    cols = [c for c in base.columns if c not in ("gb", "site", "kind")]
    leaking: set[str] = set()
    for i in rng.integers(400, len(one) - 1, n_checks):
        t = one.ts.iloc[i]
        cut = t - pd.Timedelta(hours=min_lag)  # last hour the forecaster may see
        scrambled = one.copy()
        future = scrambled.ts > cut
        scrambled.loc[future, "gb"] = rng.uniform(0, 1000, future.sum())
        after = build(scrambled).set_index("ts").loc[t, cols]
        before = base.loc[t, cols]
        diff = ~np.isclose(after.astype(float), before.astype(float), equal_nan=True)
        leaking |= {str(c) for c in np.array(cols)[diff]}
    return sorted(leaking)
