# Evaluation: WindFM against naive baselines

This page scores WindFM's zero-shot forecasts and four naive forecasts on the
same forecast windows. The data is the Hill of Towie wind farm (Scotland):
all 21 turbines, 216 windows, 2020.
Raw numbers: [`outputs/evaluation/baselines_hot2020/`](../outputs/evaluation/baselines_hot2020/).

## Result

- **Persistence:** WindFM beats it at every horizon. At 24 h WindFM's MAE is
  **7.2% lower** (95% CI 0.2% to 13.5%). At 168 h it is 17% lower.
- **Climatology** (2019 mean): WindFM beats it on MAE from 24 to 72 h and ties
  at 168 h. On RMSE it beats climatology at 24 h, ties at 48 and 72 h and
  **loses at 168 h**.
- **Blend** (Nielsen persistence-to-climatology reference): WindFM **ties on
  MAE at every horizon** (+3% to +5%, with every interval including 0). It
  **loses on RMSE at every horizon**: its RMSE is 7% to 9% higher.
- **Probabilistic:** WindFM's CRPS beats the climatological distribution from
  24 to 72 h and ties at 168 h. Its 5–95% band covers 82.7% (24 h) to 86.0%
  (168 h) of the measured hours. With 50 samples, a perfectly calibrated band
  would cover about 86.5% (see Caveats).

So the defensible 24 h sentence is: *WindFM cut the mean absolute error by
about 7% relative to persistence (95% CI 0–14%) but was no better than the
standard persistence-to-climatology reference.*

## Setup

**Data.** Hill of Towie open dataset (Zenodo record 22662930, CC-BY-4.0).
It has 21 Siemens SWT-2.3-VS-82 turbines rated at 2.3 MW.
`src/data/hot_loader.py` turns the 10-minute SCADA into hourly means. The
evaluation year is `2020.zip`. The baselines are fitted on `2019.zip`, whose
last hour (2020-01-01 00:00) comes before the first forecast origin
(2020-01-11). `evaluate.py` refuses to run if they overlap.

**What WindFM sees.** WindFM gets the turbine's own measured history: 240 h of
wind speed, yaw position (used as a wind-direction proxy), power, air density,
temperature and a constant pressure. The app instead gives WindFM power
derived from weather data. These numbers therefore describe WindFM continuing
measured SCADA, not the accuracy of the app's chart.

**Windows.** Each turbine *k* (0 to 20) gets forecast origins at
2020-01-01 00:00 UTC + 240 h + round(*k* × 720 / 21) h + *j* × 720 h.
A window is kept only if all 408 hours (240 of context, 168 of forecast) are
present. Of 245 grid origins, 216 qualified, giving 7 to 12 windows per
turbine. A turbine's windows are 30 days apart and never overlap. Across the
farm the origins are staggered by about 34 h, so all 216 windows start at
different times.

WindFM draws 50 samples (temperature 1, top-p 1, seed 0, Apple MPS) for
168 h once per window. The 24, 48 and 72 h scores use the first hours of that
forecast. WindFM's sampler and tokenizer decoder are both causal, so those
hours have the same distribution as a shorter run.

**Methods.** None of them uses information from the forecast period.

| Method | Forecast for hours 1..h after the origin |
|---|---|
| WindFM | Median of the 50 samples (the statistic the app plots as P50, from its own 30 samples by default). |
| persistence | Last measured hourly power before the origin, repeated. |
| climatology | The turbine's mean hourly power over all of 2019 (0.47 to 0.82 MW across turbines). |
| climatology (median) | The median of the same 2019 hours. A constant forecast has its lowest MAE at the median. |
| blend | clim + ρ(k) × (p_last − clim), where ρ(k) is the lag-k autocorrelation of the turbine's 2019 hourly power (farm mean ρ(1) = 0.92, ρ(24) = 0.28, ρ(168) = 0.02). Source: Nielsen et al. 1998, *Wind Energy* 1:29–34. |
| climatological distribution | All 2019 hourly values of the turbine (about 8,700), used as an ensemble. Only used for CRPS and the 90% band. |

**Metrics.** MAE and RMSE pool all forecast hours 1..h of all 216 windows.
They are given in MW and as a share of the 2.3 MW rating.

Skill = 1 − error(WindFM) / error(baseline). For example, +0.10 means
WindFM's error is 10% lower than the baseline's. RMSE skill compares RMSEs.

The 95% intervals come from a block bootstrap with 2,000 resamples. Windows
are grouped into 14-day blocks of origin time (25 blocks), so windows with
overlapping weather stay together.

**Verdict:** *beats* or *loses* means the whole interval lies above or below
0. Anything else is a *tie*.

"Turbines > 0" shows on how many of the 21 turbines WindFM's MAE skill,
computed on that turbine's own windows, is positive. The range of those
per-turbine skills follows in brackets.

## Results

Errors per method, Hill of Towie 2020, 216 windows, 21 turbines.

| Horizon | Method | MAE (MW) | MAE (% of 2.3 MW) | RMSE (MW) | RMSE (% of 2.3 MW) |
|---|---|---|---|---|---|
| 24 h | **WindFM** | **0.445** | **19.3** | **0.636** | **27.7** |
| 24 h | persistence | 0.479 | 20.8 | 0.710 | 30.9 |
| 24 h | climatology | 0.576 | 25.0 | 0.698 | 30.4 |
| 24 h | climatology (median) | 0.546 | 23.7 | 0.758 | 32.9 |
| 24 h | blend | 0.459 | 20.0 | 0.589 | 25.6 |
| 48 h | **WindFM** | **0.485** | **21.1** | **0.683** | **29.7** |
| 48 h | persistence | 0.557 | 24.2 | 0.792 | 34.4 |
| 48 h | climatology | 0.573 | 24.9 | 0.698 | 30.3 |
| 48 h | climatology (median) | 0.546 | 23.7 | 0.760 | 33.0 |
| 48 h | blend | 0.504 | 21.9 | 0.634 | 27.6 |
| 72 h | **WindFM** | **0.503** | **21.9** | **0.703** | **30.6** |
| 72 h | persistence | 0.600 | 26.1 | 0.840 | 36.5 |
| 72 h | climatology | 0.575 | 25.0 | 0.702 | 30.5 |
| 72 h | climatology (median) | 0.551 | 23.9 | 0.766 | 33.3 |
| 72 h | blend | 0.527 | 22.9 | 0.658 | 28.6 |
| 168 h | **WindFM** | **0.534** | **23.2** | **0.738** | **32.1** |
| 168 h | persistence | 0.646 | 28.1 | 0.884 | 38.4 |
| 168 h | climatology | 0.572 | 24.9 | 0.697 | 30.3 |
| 168 h | climatology (median) | 0.542 | 23.6 | 0.755 | 32.8 |
| 168 h | blend | 0.549 | 23.9 | 0.675 | 29.4 |

Skill of WindFM against each baseline, with the 95% block-bootstrap interval.

| Horizon | Baseline | MAE skill [95% CI] | Verdict | RMSE skill [95% CI] | Verdict | Turbines > 0 (range) |
|---|---|---|---|---|---|---|
| 24 h | persistence | +0.072 [+0.002, +0.135] | beats | +0.104 [+0.037, +0.170] | beats | 15/21 (−0.35 to +0.32) |
| 24 h | climatology | +0.227 [+0.165, +0.295] | beats | +0.089 [+0.032, +0.146] | beats | 21/21 (+0.01 to +0.56) |
| 24 h | climatology (median) | +0.185 [+0.108, +0.255] | beats | +0.160 [+0.081, +0.223] | beats | 16/21 (−0.15 to +0.42) |
| 24 h | blend | +0.031 [−0.018, +0.086] | tie | −0.079 [−0.126, −0.029] | loses | 12/21 (−0.31 to +0.38) |
| 48 h | persistence | +0.130 [+0.062, +0.194] | beats | +0.139 [+0.082, +0.194] | beats | 16/21 (−0.19 to +0.32) |
| 48 h | climatology | +0.153 [+0.092, +0.225] | beats | +0.022 [−0.021, +0.071] | tie | 20/21 (−0.01 to +0.40) |
| 48 h | climatology (median) | +0.112 [+0.056, +0.169] | beats | +0.102 [+0.041, +0.154] | beats | 18/21 (−0.14 to +0.41) |
| 48 h | blend | +0.038 [−0.018, +0.102] | tie | −0.076 [−0.110, −0.037] | loses | 14/21 (−0.12 to +0.28) |
| 72 h | persistence | +0.161 [+0.101, +0.219] | beats | +0.163 [+0.115, +0.214] | beats | 17/21 (−0.15 to +0.41) |
| 72 h | climatology | +0.125 [+0.060, +0.201] | beats | −0.002 [−0.049, +0.048] | tie | 20/21 (−0.02 to +0.35) |
| 72 h | climatology (median) | +0.086 [+0.028, +0.147] | beats | +0.082 [+0.017, +0.138] | beats | 16/21 (−0.16 to +0.36) |
| 72 h | blend | +0.046 [−0.015, +0.114] | tie | −0.069 [−0.105, −0.031] | loses | 14/21 (−0.11 to +0.25) |
| 168 h | persistence | +0.174 [+0.114, +0.239] | beats | +0.165 [+0.112, +0.229] | beats | 15/21 (−0.10 to +0.42) |
| 168 h | climatology | +0.067 [−0.005, +0.152] | tie | −0.059 [−0.108, −0.007] | loses | 15/21 (−0.04 to +0.37) |
| 168 h | climatology (median) | +0.016 [−0.038, +0.072] | tie | +0.023 [−0.036, +0.076] | tie | 10/21 (−0.13 to +0.22) |
| 168 h | blend | +0.029 [−0.042, +0.110] | tie | −0.093 [−0.137, −0.047] | loses | 13/21 (−0.10 to +0.32) |

WindFM as a probabilistic forecast. The 5–95% and 25–75% bands are the
percentiles of the 50 samples. The climatological 90% band is the 5th to 95th
percentile of the turbine's 2019 hours.

| Horizon | WindFM CRPS (MW) | Clim. distribution CRPS (MW) | CRPS skill [95% CI] | Verdict | WindFM 90% coverage | WindFM 90% width (MW) | WindFM 50% coverage | WindFM 50% width (MW) | Clim. 90% coverage / width (MW) |
|---|---|---|---|---|---|---|---|---|---|
| 24 h | 0.314 | 0.373 | +0.159 [+0.093, +0.222] | beats | 82.7% | 1.550 | 46.2% | 0.727 | 94.3% / 2.069 |
| 48 h | 0.337 | 0.373 | +0.097 [+0.048, +0.148] | beats | 85.0% | 1.641 | 47.2% | 0.789 | 94.1% / 2.069 |
| 72 h | 0.348 | 0.376 | +0.074 [+0.019, +0.129] | beats | 85.7% | 1.664 | 47.0% | 0.805 | 93.8% / 2.069 |
| 168 h | 0.368 | 0.372 | +0.011 [−0.042, +0.068] | tie | 86.0% | 1.721 | 47.1% | 0.860 | 94.0% / 2.069 |

## Caveats

- **Measured history, not the app.** WindFM's input here is measured SCADA.
  The app's weather-derived input has not been tested against measured
  output.
- **Band coverage with 50 samples.** The bands are `np.percentile` of 50
  samples. Even a perfectly calibrated forecast would show about 86.5%
  coverage for the 5–95% band and 48.2% for the 25–75% band (400,000
  simulated draws, in `provenance.json`). Against that reference, WindFM is
  slightly too narrow at 24 h (82.7%, 46.2%) and close to calibrated from
  48 h on.
- **Point forecast.** WindFM's point forecast is the sample median, which is
  the best choice for MAE but not for RMSE. Using the sample mean, WindFM's
  RMSE would be 0.613, 0.643, 0.655 and 0.684 MW against the blend's 0.589,
  0.634, 0.658 and 0.675 MW. That is close to the blend from 48 h on, but no
  interval was computed for it (`rmse_sample_mean` in the JSON).
- **CRPS estimate.** `metrics.crps` uses the 1/N² estimator, which
  overstates a 50-sample CRPS by E|X − X′| / 100. Estimated from WindFM's band
  widths, that is roughly 0.005 MW, or about 1.5% of its CRPS. With about
  8,700 values, the 2019 distribution is barely affected, so this works
  against WindFM.
- **Scope was reduced to fit about one hour of compute (51.8 min):**
  - one year (2020) and one sampling seed;
  - 50 samples;
  - one forecast origin per turbine every 720 h.
  Kelmarsh, Penmanshiel and SDWPF were not run.
- **2020 was windier than 2019.** The farm-mean hourly power was 0.654 MW in
  2020 against 0.623 MW in 2019. That is normal year-to-year variation, which
  a climatology cannot know about.
- **The README's evaluation table comes from the earlier protocol.** That
  protocol used 5 turbines and 10 windows each, chosen separately for each
  horizon from about 26 distinct days. A bug in WindFM's predictor also kept
  only 24 samples at 24 h. Those windows were easier: persistence's 24 h MAE
  on them is 0.364 MW, against 0.479 MW on the 216 windows here
  ([`old_windows_check.json`](../outputs/evaluation/baselines_hot2020/old_windows_check.json)).
  WindFM's 24 h skill against persistence on the old windows (0.11) is in line
  with the 0.07 [0.00, 0.14] found here. The lower absolute MAE in the README
  (0.323 MW, against 0.445 MW here) mostly reflects which windows were picked.
- **Environment.** These numbers come from an existing interpreter (Python
  3.12, torch 2.13, pandas 3.0.5), not from a fresh install of
  `requirements.txt`. See `provenance.json`.

## Reproduce

```bash
# data/hill_of_towie/raw/ needs hot_2020.zip (Zenodo 2020.zip) and
# hot_metadata.csv. 2019.zip goes in raw/2019/ so the default hot*.zip glob
# does not pick it up.
python -m src.data.hot_loader
python -m src.data.hot_loader --zips data/hill_of_towie/raw/2019/2019.zip --out reference.parquet
python scripts/evaluate.py --datasets hill_of_towie --n_samples 50 \
    --pred_horizons 24,48,72,168 --origin_stride 720 --seed 0 --device mps \
    --output_dir outputs/evaluation/baselines_hot2020
```
