# traffic-forecasting-lag-features

Day-ahead forecasts of hourly data traffic for 30 cell sites, using one global LightGBM model built on lag,
window and calendar features. The main focus is which features are actually available when the forecast is
made. It includes a feature audit that catches features that look into the future, which shuffled
cross-validation does not.

## Data

Synthetic hourly traffic (GB) for 30 sites over 26 weeks (131,040 rows):

- **Site types.** Business sites are busy on weekdays, residential sites in the evenings and at weekends,
  mixed sites in between. One stadium site spikes about 3.5× on game nights.
- **Patterns.** A daily curve (morning commute, evening peak), slow growth, and two 3-hour maintenance drops
  per site.
- **Noise.** Persistent shocks (an hourly AR(1) with φ = 0.93, like weather or a nearby incident) plus
  independent hourly noise.

The game schedule is published in advance, so it is a legitimate future-known feature.

## Setup

- Forecasts are made 24 hours ahead, so every lag and window must start at least 24 hours back.
- Features: `lag_24`, `lag_48`, `lag_168`, `lag_336`; mean of the 6 most recent known hours; mean of the
  same hour over the last 28 days; hour, weekday, weekend flag; site and site type as categoricals; a
  game-night flag.
- One LightGBM model covers all sites. It's tested on the last 4 weeks and scored with WAPE (total absolute
  error / total traffic).

## Results (`PYTHONPATH=src python -m traffic`)

| Model | WAPE | Stadium game hours WAPE | Usable day-ahead? |
|---|---|---|---|
| same hour last week (lag 168) | 17.0% | 46.5% | yes |
| same hour yesterday (lag 24) | 21.9% | 69.8% | yes |
| mean of same hour, last 28 days | 19.3% | 55.9% | yes |
| **LightGBM day-ahead** | **12.1%** | **10.0%** | yes |
| LightGBM day-ahead, no game calendar | 12.3% | 20.4% | yes |
| LightGBM with lag 1–3 | 7.1% | 7.6% | **no**, needs the previous hour |
| LightGBM, rolling mean includes current hour | 6.9% | 7.8% | **no**, target leak |

- The global model cuts the error of the best naive baseline by 29% (17.0% → 12.1%). It works similarly
  across site types: 11.8–12.8% WAPE.
- The game calendar barely changes the overall WAPE, but it halves the error on the hours that matter most
  for capacity at the stadium (20.4% → 10.0%).
- Lag-1 features look much better (7.1%), but they answer a different question: forecasting the next hour,
  not the next day. Most of the remaining day-ahead error comes from the shocks: after 24 hours only
  0.93²⁴ ≈ 17.5% of a shock remains, so yesterday can't tell you much about today's deviations.

## Leakage: what catches it and what doesn't

The leaky variant computes the 6-hour mean with `rolling(6).mean()` and no `shift`, so it includes the hour
being predicted. That's an easy mistake to make.

| | Time split | Shuffled 4-fold |
|---|---|---|
| Day-ahead features | 12.1% | 11.9% |
| Leaky features | 6.9% | 6.7% |

Neither evaluation flags it. Both report the leaky model as having over 40% lower error. Validation compares models,
but it can't tell you whether a feature would exist at prediction time.

`traffic.audit.audit_features` checks that directly. For sample hours `t`, it replaces every value after the
forecast time (`t − 24h`) with random numbers, rebuilds the features, and reports any feature that changed:

```
day-ahead            clean
leaky rolling mean   ['mean_6h']
lag 1-3 set          ['lag_1', 'lag_2', 'lag_3', 'mean_6h']
```

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m traffic
pytest -q
```
