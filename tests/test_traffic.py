import numpy as np
import pandas as pd
import pytest

from traffic.audit import audit_features
from traffic.data import make_traffic
from traffic.evaluate import fit_predict, time_split, wape
from traffic.features import make_features


@pytest.fixture(scope="module")
def small():
    return make_traffic(n_sites=4)


def test_wape():
    assert wape([10, 10], [9, 12]) == pytest.approx(15.0)


def test_lags_are_per_site(small):
    f = make_features(small, 24)
    s1 = f[f.site == "S01"].reset_index(drop=True)
    assert np.isnan(s1.lag_24.iloc[23]) and s1.lag_24.iloc[24] == s1.gb.iloc[0]


def test_day_ahead_has_no_short_lags(small):
    f = make_features(small, 24)
    assert not {"lag_1", "lag_2", "lag_3"} & set(f.columns)


def test_audit_passes_day_ahead_and_flags_leaks(small):
    assert audit_features(small, lambda x: make_features(x, 24), 24, n_checks=5) == []
    assert audit_features(small, lambda x: make_features(x, 24, leaky=True), 24, n_checks=5) == ["mean_6h"]
    assert "lag_1" in audit_features(small, lambda x: make_features(x, 1), 24, n_checks=5)


def test_time_split_keeps_test_after_train(small):
    train, test = time_split(make_features(small, 24))
    assert train.ts.max() < test.ts.min()
    assert test.ts.dt.normalize().nunique() == 28


def test_lightgbm_beats_last_week(small):
    train, test = time_split(make_features(small, 24))
    assert wape(test.gb, fit_predict(train, test)) < wape(test.gb, test.lag_168)
