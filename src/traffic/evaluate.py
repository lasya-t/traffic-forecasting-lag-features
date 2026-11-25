from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from traffic.features import feature_columns, make_features

PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: total absolute error / total traffic."""
    return float(100 * np.abs(np.asarray(y) - np.asarray(yhat)).sum() / np.abs(np.asarray(y)).sum())


def time_split(feat: pd.DataFrame, test_weeks: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = feat.ts.max() - pd.Timedelta(weeks=test_weeks) + pd.Timedelta(hours=1)
    train = feat[(feat.ts < cut)].dropna(subset=["lag_336"] if "lag_336" in feat else None)
    return train, feat[feat.ts >= cut]


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    cols = feature_columns(train)
    model = lgb.LGBMRegressor(**PARAMS).fit(train[cols], train.gb)
    return model.predict(test[cols])


def random_cv_wape(feat: pd.DataFrame, folds: int = 4) -> float:
    """Shuffled K-fold on the same rows: neighbouring hours end up on both sides of the split."""
    data = feat.dropna(subset=["lag_336"]).reset_index(drop=True)
    preds = np.zeros(len(data))
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(data):
        preds[te] = fit_predict(data.iloc[tr], data.iloc[te])
    return wape(data.gb, preds)


def game_hours(test: pd.DataFrame) -> np.ndarray:
    from traffic.data import game_nights
    return ((test.site == "S00") & test.ts.dt.normalize().isin(game_nights())
            & test.ts.dt.hour.between(18, 22)).to_numpy()


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    day_ahead = make_features(df, min_lag=24)
    train, test = time_split(day_ahead)
    gh = game_hours(test)

    def add(name, test_rows, yhat, usable, note=""):
        rows.append({"model": name, "wape_%": wape(test_rows.gb, yhat),
                     "stadium_game_hours_wape_%": wape(test_rows.gb[gh], np.asarray(yhat)[gh]),
                     "usable_day_ahead": usable, "note": note})

    add("same hour last week (lag 168)", test, test.lag_168, True)
    add("same hour yesterday (lag 24)", test, test.lag_24, True)
    add("mean of same hour, last 28 days", test, test.same_hour_mean_28d, True)
    add("lightgbm day-ahead", test, fit_predict(train, test), True)

    no_ev = make_features(df, min_lag=24, with_events=False)
    tr2, te2 = time_split(no_ev)
    add("lightgbm day-ahead, no game calendar", te2, fit_predict(tr2, te2), True)

    one_step = make_features(df, min_lag=1)
    tr3, te3 = time_split(one_step)
    add("lightgbm with lag 1-3", te3, fit_predict(tr3, te3), False, "needs the previous hour")

    leaky = make_features(df, min_lag=24, leaky=True)
    tr4, te4 = time_split(leaky)
    add("lightgbm, rolling mean includes current hour", te4, fit_predict(tr4, te4), False, "target leak")
    return pd.DataFrame(rows)
