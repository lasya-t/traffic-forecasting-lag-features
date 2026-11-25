"""python -m traffic"""
import pandas as pd

from traffic.audit import audit_features
from traffic.data import make_traffic
from traffic.evaluate import fit_predict, random_cv_wape, run_all, time_split, wape
from traffic.features import make_features

pd.set_option("display.width", 160)


def main() -> None:
    df = make_traffic()
    print(f"sites={df.site.nunique()}  hours/site={df.groupby('site').size().iloc[0]}  "
          f"test = last 4 weeks, forecasts made 24h ahead")

    res = run_all(df)
    print("\n== day-ahead accuracy on the last 4 weeks\n" + res.round(1).to_string(index=False))

    feat = make_features(df, 24)
    train, test = time_split(feat)
    pred = fit_predict(train, test)
    by_kind = pd.DataFrame({"kind": test.kind.astype(str), "y": test.gb, "p": pred}).groupby("kind").apply(
        lambda g: round(wape(g.y, g.p), 1), include_groups=False)
    print("\n== lightgbm day-ahead WAPE by site type\n" + by_kind.to_string())

    print("\n== does shuffled k-fold notice the leak?")
    print(f"day-ahead features: time split {res['wape_%'][3]:.1f}%  shuffled 4-fold {random_cv_wape(feat):.1f}%")
    leaky = make_features(df, 24, leaky=True)
    print(f"leaky features:     time split {res['wape_%'][6]:.1f}%  shuffled 4-fold {random_cv_wape(leaky):.1f}%")

    print("\n== feature audit for a 24h-ahead forecast (features that see the future)")
    for name, build in [("day-ahead", lambda x: make_features(x, 24)),
                        ("leaky rolling mean", lambda x: make_features(x, 24, leaky=True)),
                        ("lag 1-3 set", lambda x: make_features(x, 1))]:
        print(f"{name:20s}", audit_features(df, build, min_lag=24) or "clean")


if __name__ == "__main__":
    main()
