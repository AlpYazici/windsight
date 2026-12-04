# Evaluation: WindFM against naive baselines

This page scores WindFM's zero-shot forecasts and four naive forecasts on the
same forecast windows. The data is the Hill of Towie wind farm (Scotland):
all 21 turbines, 216 windows, 2020.
Raw numbers: [`outputs/evaluation/baselines_hot2020/`](../outputs/evaluation/baselines_hot2020/).

## Result

- **Persistence:** WindFM beats it at every horizon. At 24 h WindFM's MAE is
  **7.2% lower** (95% CI 0.2% to 13.5%). At 168 h it is 17% lower. A second
  sampling seed gives 7.4% at 24 h; pooled over both seeds it is 7.3%
  (95% CI 0.7% to 13.3%). See
  [Sampling noise and bootstrap block length](#sampling-noise-and-bootstrap-block-length).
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

- **The app's own pipeline** (history built from weather, not measured): no
  significant MAE difference from WindFM on measured history (skill +0.02,
  95% CI −0.04 to +0.07 at 24 h), with a power curve fitted to this farm's
  2019 SCADA and archive weather as history. Its 24 h advantage over
  persistence is not robust: pooled over two sampling seeds it is a tie.
  Its bands hold only 71–73% of the measured hours. See
  [The app's own pipeline](#the-apps-own-pipeline-against-measured-output).

So the defensible 24 h sentence is: *WindFM cut the mean absolute error by
about 7% relative to persistence (95% CI 1–13% over two sampling seeds) but
was no better than the standard persistence-to-climatology reference.*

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
overlapping weather stay together. The intervals cover the choice of windows
only, not WindFM's sampling noise; a second seed and other block lengths are
in [Sampling noise and bootstrap block length](#sampling-noise-and-bootstrap-block-length).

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
  The app's weather-derived input is tested in
  [The app's own pipeline](#the-apps-own-pipeline-against-measured-output).
- **Band coverage with 50 samples.** The bands are `np.percentile` of 50
  samples. Even a perfectly calibrated forecast would show 86.5% coverage
  for the 5–95% band and 48.0% for the 25–75% band: 0.9 × 49/51 and
  0.5 × 49/51 (a 400,000-draw simulation in `provenance.json` agrees).
  Against that reference, WindFM is slightly too narrow at 24 h (82.7%,
  46.2%) and close to calibrated from 48 h on.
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
  - one year (2020) and one sampling seed (a second seed was run later, see
    [Sampling noise and bootstrap block length](#sampling-noise-and-bootstrap-block-length));
  - 50 samples;
  - one forecast origin per turbine every 720 h.
  Kelmarsh, Penmanshiel and SDWPF were not run.
- **2020 was windier than 2019.** The farm-mean hourly power was 0.654 MW in
  2020 against 0.623 MW in 2019. That is normal year-to-year variation, which
  a climatology cannot know about.
- **Earlier versions of the README reported numbers from an older
  protocol** (`outputs/evaluation/results_windfm.json`). That protocol used 5
  turbines and 10 windows each, chosen separately for each horizon from about
  26 distinct days. A bug in WindFM's predictor also kept only 24 samples at
  24 h. Those windows were easier: persistence's 24 h MAE on them is
  0.364 MW, against 0.479 MW on the 216 windows here
  ([`old_windows_check.json`](../outputs/evaluation/baselines_hot2020/old_windows_check.json)).
  WindFM's 24 h skill against persistence on the old windows (0.11) is in line
  with the 0.07 [0.00, 0.14] found here. The lower absolute MAE reported then
  (0.323 MW, against 0.445 MW here) mostly reflects which windows were picked.
  The current `evaluate.py` cannot regenerate those files (the old protocol
  is in commit `bae686b`). The SDWPF numbers reported then come from the same
  older protocol and were not re-run.
- **Environment.** These numbers come from an existing interpreter (Python
  3.12, torch 2.13, pandas 3.0.5), not from a fresh install of
  `requirements.txt`. See `provenance.json`.

## The app's own pipeline against measured output

Everything above gives WindFM the turbine's measured history. The app never
has measured power. It takes 10 days of Open-Meteo weather, turns hub-height
wind into power with the turbine's power curve and lets WindFM continue that
synthetic series. [`scripts/evaluate_app.py`](../scripts/evaluate_app.py) runs
that pipeline for past forecast origins on the same 216 windows and scores it
against the measured output.
Raw numbers: [`outputs/evaluation/app_pipeline_hot2020/`](../outputs/evaluation/app_pipeline_hot2020/).

### Result

- **Weather history instead of measured history: no significant difference
  in point accuracy, under conditions that favour the weather history.**
  With the same 50 samples, scored the same way, WindFM's MAE on
  weather-derived history is 0.436 / 0.482 / 0.503 / 0.522 MW at
  24 / 48 / 72 / 168 h. On measured history it is 0.445 / 0.485 / 0.503 /
  0.534 MW. Every MAE and CRPS difference is a tie (MAE skill +0.019,
  95% CI −0.037 to +0.068 at 24 h), which is not the same as showing they are
  equal. RMSE ties up to 72 h and is 3% lower on weather history at 168 h.
  The power curve was fitted to this farm's 2019 SCADA, the history is
  archive (analysis) weather rather than the live forecast API, and the
  measured-history input has a yaw-averaging flaw (see the caveats below).
- **The bands got worse.** On weather history the 5–95% band holds the
  measured output 74–76% of the time. On measured history it holds 83–86%,
  and a calibrated 50-sample band would hold about 86.5%. The band is 0.2 to
  0.3 MW narrower. The 25–75% band holds 39–41%, against about 48% if
  calibrated.
- **The band the app shows is too narrow.** With its default 30 samples and
  its post-processing, the app's 5–95% band held 71–73% of measured hours. A
  calibrated 30-sample band would hold about 84%.
- **Against the naive baselines.** This is the app without weather of the
  forecast hours (clipping only, see Methods):
  - It beats persistence from 48 h on (19% lower MAE at 168 h). At 24 h its
    MAE is 9% lower (95% CI 0% to 16%), but this does not survive a second
    sampling seed: seed 1 gives 8.1%, a tie, and the two seeds pooled give
    8.6% (95% CI −0.2% to 15.7%), also a tie.
  - It beats climatology on MAE at every horizon.
  - Against the persistence-to-climatology blend it beats on MAE at 24 h
    with this seed, but the interval touches 0 (+5% [0%, +11%]); with seed 1
    and with both seeds pooled it is a tie. From 48 h on it ties.
  - **It loses to the blend on RMSE at every horizon**, with an RMSE 6% to 7%
    higher.
- **Weather alone does far better.** Put the archive wind of the forecast
  hours through the same power curve, with no neural network, and MAE is
  0.25 MW at every horizon. That is about half the app's error. This number
  uses analysed weather of the forecast hours, so it is a ceiling, not a
  forecast. It does show where the information is. Apart from zeroing calm
  hours, the app does not use the forecast weather at all.
- **The cut-in/cut-out step helps, but only with perfect weather.** The app
  as coded sets a sample to 0 where the forecast-hour wind is below cut-in.
  With the archive wind, that lowers MAE by 5–6% (0.436 to 0.414 MW at 24 h,
  0.522 to 0.491 MW at 168 h). That is enough to beat measured-history WindFM
  by 5–8%. The gain comes from knowing the calm hours in advance, so it is
  optimistic: the live app only has a forecast of the wind.

So the defensible sentence about the app is: *on Hill of Towie 2020, with a
power curve fitted to the farm's 2019 SCADA, archive weather as history and
no weather of the forecast hours, the app's weather-driven pipeline showed no
significant MAE difference from WindFM on measured history (MAE 0.44 MW at
24 h, 19% of rating; skill +0.02, 95% CI −0.04 to +0.07). Its MAE was 19%
lower than persistence at 168 h; at 24 h it was about 9% lower, but the 95%
interval over two sampling seeds includes zero. Its 5–95% band held only
71–73% of measured hours, and it lost to the persistence-to-climatology
reference on RMSE.*

### Setup

**Code path.** For each window the script takes the Open-Meteo weather of the
240 hours before the origin and the 168 hours from it. It then calls the
app's own functions, the same ones `predict()` calls:
- `weather._hourly_to_windfm`: hub-height wind at 59 m from the 10 m and 80 m
  wind, air density and units;
- `predictor.prepare_model_inputs`: splits the weather one hour before the
  origin and sets the history's power to the power curve of its wind;
- `predictor.sample_power`: WindFM, temperature 1, top-p 1;
- `predictor.constrain_samples`.

Only the weather request and the split time differ from the live app.

**Weather.** The script makes one request to the Open-Meteo Historical
Weather API (archive). It asks for the app's variables, for 2020-01-01 to
2021-01-01, at the farm centroid (57.5058 N, 3.0684 W). The response is cached
in `data/open_meteo/raw/`, which is git-ignored.

For this site and year the archive's default model is ECMWF IFS at 9 km
(grid cell 57.469 N, 3.083 W, 308 m). It returned the same values as
`models=ecmwf_ifs`. That archive is assembled from the first hours of
operational runs, so it is close to an analysis. The live app instead takes
the past 10 days from the forecast API (`past_days`): similar data, but not
the same.

**No archived forecasts for 2020.** Open-Meteo appears to have none for
this site and year:
- The Historical Forecast API returned only nulls for the probed day
  (2020-06-01) for every named model tried (GFS, ICON, ECMWF IFS 0.25°,
  UKMO, Météo-France). Its default returned the archive values (probed for
  2020-01-01).
- The Previous Runs API also returned nulls for 2020-06-01.

Only these single days were probed, so this is strong evidence, not proof,
that no archived forecasts exist for the whole year.

The requests and answers are in
[`open_meteo_coverage.json`](../outputs/evaluation/app_pipeline_hot2020/open_meteo_coverage.json).
This is why the weather-driven baseline below uses archive wind and is an
upper bound.

**Turbine and windows.** All 21 turbines are modelled as SWT-2.3-VS-82 at one
grid cell, so they all get the same weather. The windows, origins, reference
year, baselines and block bootstrap are those of `evaluate.py`. The script
checks that the 216 windows match the measured-history run and that the
baselines' per-window errors agree (largest difference 3 × 10⁻¹³ MW).

**Samples.** WindFM draws 50 samples per window (seed 0, Apple MPS), as in the
measured-history run. The app's default of 30 is scored from the first 30 of
the same samples.

**Methods.**

| Method | Forecast for hours 1..h after the origin |
|---|---|
| WindFM, measured history | Read from `baselines_hot2020/results_windfm.json`, not re-run. Raw samples. |
| WindFM, weather history (raw) | The app's samples before post-processing, scored exactly like the measured-history run. Comparing these two rows isolates the effect of the history. |
| App, no forecast-hour weather | The same samples clipped to [0, 2.3 MW]. It uses no weather of the forecast hours, so it is the fair estimate of the app. |
| App as coded | Clipped, and set to 0 where the forecast-hour wind is below cut-in (3 m/s) or above cut-out (25 m/s), as `predict()` does. Here that wind is the archive wind; in the live app it is a forecast. So this row is optimistic. The archive wind was below cut-in in 10.8% of the 2020 hours, and in those hours the farm's measured power averaged 0.017 MW. |
| persistence, climatology, blend | As above, from measured power. |
| archive wind → power curve | The power curve applied to the archive wind of the forecast hours. This is the calculation the app does for its history. **Not a forecast:** it uses analysed weather of the forecast hours, so it is an upper bound for a forecast driven by weather. A real 1–7 day wind forecast would do worse, and worse still at longer lead times. |

### Results

MAE in MW (and as a share of the 2.3 MW rating), 216 windows, 21 turbines.

| Method | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|
| WindFM, measured history | 0.445 (19.3%) | 0.485 (21.1%) | 0.503 (21.9%) | 0.534 (23.2%) |
| WindFM, weather history (raw) | 0.436 (19.0%) | 0.482 (21.0%) | 0.503 (21.9%) | 0.522 (22.7%) |
| **App, no forecast-hour weather** | **0.436 (18.9%)** | **0.482 (20.9%)** | **0.503 (21.9%)** | **0.522 (22.7%)** |
| App as coded (optimistic) | 0.414 (18.0%) | 0.457 (19.9%) | 0.476 (20.7%) | 0.491 (21.4%) |
| App as coded, first 30 samples (app default) | 0.412 (17.9%) | 0.458 (19.9%) | 0.478 (20.8%) | 0.495 (21.5%) |
| persistence | 0.479 (20.8%) | 0.557 (24.2%) | 0.600 (26.1%) | 0.646 (28.1%) |
| climatology (2019 mean) | 0.576 (25.0%) | 0.573 (24.9%) | 0.575 (25.0%) | 0.572 (24.9%) |
| climatology (2019 median) | 0.546 (23.7%) | 0.546 (23.7%) | 0.551 (23.9%) | 0.542 (23.6%) |
| blend | 0.459 (20.0%) | 0.504 (21.9%) | 0.527 (22.9%) | 0.549 (23.9%) |
| archive wind → power curve (upper bound, not a forecast) | 0.251 (10.9%) | 0.250 (10.9%) | 0.251 (10.9%) | 0.250 (10.9%) |

RMSE in MW.

| Method | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|
| WindFM, measured history | 0.636 | 0.683 | 0.703 | 0.738 |
| WindFM, weather history (raw) | 0.622 | 0.677 | 0.698 | 0.714 |
| **App, no forecast-hour weather** | **0.622** | **0.677** | **0.698** | **0.714** |
| App as coded (optimistic) | 0.610 | 0.665 | 0.686 | 0.701 |
| App as coded, first 30 samples (app default) | 0.609 | 0.666 | 0.688 | 0.705 |
| persistence | 0.710 | 0.792 | 0.840 | 0.884 |
| climatology (2019 mean) | 0.698 | 0.698 | 0.702 | 0.697 |
| climatology (2019 median) | 0.758 | 0.760 | 0.766 | 0.755 |
| blend | 0.589 | 0.634 | 0.658 | 0.675 |
| archive wind → power curve (upper bound, not a forecast) | 0.392 | 0.386 | 0.387 | 0.389 |

Bands: 5–95% coverage / 25–75% coverage (mean 5–95% width). A calibrated
band would cover about 86.5% / 48% with 50 samples and about 84% / 47% with
30.

| Method | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|
| WindFM, measured history | 82.7% / 46.2% (1.55 MW) | 85.0% / 47.2% (1.64 MW) | 85.7% / 47.0% (1.66 MW) | 86.0% / 47.1% (1.72 MW) |
| WindFM, weather history (raw) | 74.3% / 39.5% (1.26 MW) | 76.1% / 40.5% (1.39 MW) | 75.9% / 39.7% (1.44 MW) | 75.6% / 38.7% (1.52 MW) |
| App, no forecast-hour weather | 73.9% / 40.0% (1.24 MW) | 75.5% / 40.7% (1.37 MW) | 75.3% / 39.7% (1.42 MW) | 75.0% / 38.6% (1.49 MW) |
| App as coded (optimistic) | 72.8% / 43.0% (1.14 MW) | 74.6% / 44.2% (1.26 MW) | 74.4% / 43.6% (1.29 MW) | 74.5% / 43.0% (1.35 MW) |
| **App as coded, first 30 samples (app default)** | **70.6% / 42.9% (1.10 MW)** | **72.8% / 43.3% (1.22 MW)** | **72.5% / 42.6% (1.25 MW)** | **72.4% / 42.1% (1.31 MW)** |

CRPS in MW: measured history 0.314 / 0.337 / 0.348 / 0.368; weather history
(raw) 0.315 / 0.343 / 0.356 / 0.369; app as coded 0.298 / 0.325 / 0.336 /
0.346; climatological distribution 0.373 / 0.373 / 0.376 / 0.372.

Skill = 1 − error(model) / error(reference), with the 95% block-bootstrap
interval and the verdict. All comparisons are paired on the same 216 windows.
The JSON has more pairs. Skill of the clip-only app against measured-history
WindFM is within 0.002 of the raw-sample row.

| Model vs reference | Metric | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|---|
| Weather history (raw) vs measured history | MAE | +0.019 [−0.037, +0.068] tie | +0.006 [−0.029, +0.039] tie | +0.000 [−0.032, +0.030] tie | +0.022 [−0.003, +0.046] tie |
| Weather history (raw) vs measured history | RMSE | +0.021 [−0.019, +0.061] tie | +0.009 [−0.018, +0.034] tie | +0.007 [−0.016, +0.031] tie | +0.032 [+0.015, +0.052] beats |
| Weather history (raw) vs measured history | CRPS | −0.004 [−0.054, +0.041] tie | −0.017 [−0.052, +0.016] tie | −0.023 [−0.056, +0.007] tie | −0.002 [−0.029, +0.023] tie |
| App, no forecast-hour weather vs persistence | MAE | +0.091 [+0.002, +0.164] beats | +0.135 [+0.058, +0.203] beats | +0.162 [+0.091, +0.225] beats | +0.192 [+0.124, +0.263] beats |
| App, no forecast-hour weather vs persistence | RMSE | +0.123 [+0.046, +0.196] beats | +0.146 [+0.084, +0.205] beats | +0.168 [+0.114, +0.223] beats | +0.192 [+0.134, +0.258] beats |
| App, no forecast-hour weather vs climatology | MAE | +0.243 [+0.189, +0.307] beats | +0.159 [+0.094, +0.237] beats | +0.126 [+0.055, +0.206] beats | +0.087 [+0.014, +0.169] beats |
| App, no forecast-hour weather vs climatology | RMSE | +0.109 [+0.059, +0.158] beats | +0.030 [−0.014, +0.080] tie | +0.005 [−0.042, +0.054] tie | −0.024 [−0.071, +0.027] tie |
| App, no forecast-hour weather vs climatological distribution | CRPS | +0.158 [+0.108, +0.206] beats | +0.083 [+0.031, +0.137] beats | +0.054 [−0.003, +0.113] tie | +0.010 [−0.044, +0.068] tie |
| App, no forecast-hour weather vs climatology (median) | MAE | +0.201 [+0.147, +0.254] beats | +0.118 [+0.065, +0.172] beats | +0.087 [+0.034, +0.145] beats | +0.038 [−0.010, +0.092] tie |
| App, no forecast-hour weather vs blend | MAE | +0.051 [+0.000, +0.106] beats | +0.044 [−0.016, +0.114] tie | +0.046 [−0.019, +0.119] tie | +0.050 [−0.022, +0.130] tie |
| App, no forecast-hour weather vs blend | RMSE | −0.056 [−0.100, −0.012] loses | −0.067 [−0.102, −0.029] loses | −0.062 [−0.099, −0.026] loses | −0.057 [−0.101, −0.011] loses |
| App as coded vs measured history | MAE | +0.070 [+0.007, +0.127] beats | +0.057 [+0.018, +0.095] beats | +0.054 [+0.019, +0.088] beats | +0.079 [+0.049, +0.110] beats |
| App as coded vs measured history | RMSE | +0.041 [−0.009, +0.086] tie | +0.026 [−0.004, +0.056] tie | +0.024 [−0.001, +0.050] tie | +0.050 [+0.030, +0.074] beats |
| App as coded vs blend | MAE | +0.099 [+0.043, +0.156] beats | +0.092 [+0.030, +0.168] beats | +0.097 [+0.028, +0.175] beats | +0.106 [+0.027, +0.191] beats |
| App as coded vs blend | RMSE | −0.035 [−0.077, +0.008] tie | −0.047 [−0.085, −0.009] loses | −0.043 [−0.084, −0.005] loses | −0.038 [−0.085, +0.011] tie |
| App as coded vs archive wind → power curve | MAE | −0.650 [−0.762, −0.551] loses | −0.827 [−0.944, −0.713] loses | −0.896 [−1.021, −0.773] loses | −0.964 [−1.095, −0.841] loses |

Per turbine, weather history beat measured history on MAE for 11 to 16 of the
21 turbines, depending on the horizon. The range was −0.83 to +0.24 at 24 h,
so single turbines can do much worse.

### Reading

- **History.** On these windows the weather-derived history did not cost
  point accuracy. The archive's hub-height wind is close to the turbines'
  measured nacelle wind: the 2020 means are 6.80 and 6.84 m/s, and the hourly
  correlation is 0.91. The power curve was also fitted on these turbines. So
  the synthetic history is close to the measured one in level and shape
  ([`weather_vs_measured.json`](../outputs/evaluation/app_pipeline_hot2020/weather_vs_measured.json)).
- **Bands.** What weather history loses is spread: the bands are too narrow.
  A likely reason, not tested here: the synthetic history is smoother than
  measured power, because it is model wind through a fixed curve, without
  turbine noise, stops or curtailment. WindFM scales each window by its own
  spread, so it samples narrower futures. CRPS still ties.
- **What WindFM adds.** Without weather of the forecast hours, the app only
  continues the recent past. Like WindFM on measured history, it beats
  persistence and climatology, but it does not beat the blend on RMSE. The
  power curve applied to the forecast hours' wind halves the error. The
  obvious next steps:
  - feed the forecast wind into the model, or use it directly;
  - test that on a period for which Open-Meteo has archived forecasts, since
    it has none for this site in 2020.

### Caveats for this backtest

- **Favourable to the app.** The SWT-2.3-VS-82 curve was fitted on 2019 SCADA
  from these turbines. It is therefore in-sample for the site and
  out-of-sample only in time. At other sites the app uses a published or
  generic curve. Applied to the nacelle wind of the 2020 normal-operation
  10-minute records, the generic cubic curve this repository used before
  gave a mean power 28% below the measured mean
  ([`power_curve_hot/`](../outputs/evaluation/power_curve_hot/)).
- **The measured-history input has a direction flaw.** `hot_loader.py`
  averages the 10-minute yaw position (the wind-direction proxy) into hours
  as plain numbers, so an hour that straddles north (say 350° and 10°)
  becomes about 180°. This most likely hurts the measured-history run, and
  so tilts the comparison of the two histories towards the weather history.
  Its size was not measured.
- **The archive history is slightly better than what was known in real
  time.** The last hours before each origin come from an analysis, which can
  include observations made shortly after those hours.
- **History length.** The backtest uses 240 h, as `evaluate.py` does. The live
  app uses 240 to 263 h, depending on the time of day.
- **The measured-history numbers come from a different environment**:
  torch 2.13 and pandas 3.0.5 there, torch 2.15 and pandas 3.1.2 here. Their
  samples are therefore a different random draw. The comparison is paired by
  window.
- **Timing.** Open-Meteo values are for the hour. The SCADA hourly means cover
  the 10-minute periods ending at :00 to :50. The wind correlation is highest
  with no shift (0.909; 0.908 with the archive one hour later), so nothing was
  shifted.
- **Scope.** One year, one site and one grid cell. The run took 46.3 min on
  MPS. A first, identical run (49.7 min) gave bit-identical per-window
  results. A second sampling seed is covered in the next section.

## Sampling noise and bootstrap block length

The 95% intervals above resample forecast windows only. They leave out the
Monte-Carlo noise of WindFM's own sampling, because each run used one seed.
Both evaluations were therefore re-run with sampling seed 1 on the same 216
windows ([`seed_check/`](../outputs/evaluation/seed_check/)).
[`scripts/skill_robustness.py`](../scripts/skill_robustness.py) recomputes
every skill for each seed from the stored per-window error sums, then pools
the two seeds (each window's error sums averaged over the seeds) and
recomputes the 95% intervals with 14-, 28- and 42-day blocks of origins. It
also checks that its per-seed 14-day intervals equal the stored ones (largest
difference 0).

**Result.**
- **WindFM on measured history barely moves between seeds:** its MAE skills
  change by at most 0.002 (MAE 0.445 and 0.444 MW at 24 h). Its 7% advantage
  over persistence at 24 h holds with both seeds and with every block length.
- **The app pipeline moves more:** its MAE skills change by up to 0.011
  (MAE 0.436 and 0.441 MW at 24 h). That is enough to turn its marginal 24 h
  wins over persistence and over the blend into ties.
- **Block length** changes few verdicts. Longer blocks make the app's 24 h
  result against persistence a win again ([+0.022, +0.145] with 28-day
  blocks), and make WindFM's 24 h MAE against the blend a borderline win with
  42-day blocks (lower bound +0.000). Neighbouring blocks share weather,
  which none of these intervals models, so verdicts whose bounds sit near 0
  should be read as ties.

Skill = 1 − error(model) / error(reference). Seed columns: skill and 14-day
verdict of each run. Pooled: both seeds; intervals for three block lengths.

| Comparison | Metric | Horizon | Seed 0 | Seed 1 | Pooled | 14-day blocks | 28-day blocks | 42-day blocks |
|---|---|---|---|---|---|---|---|---|
| WindFM (measured history) vs persistence | MAE | 24 h | +0.072 beats | +0.074 beats | +0.073 | [+0.007, +0.133] beats | [+0.017, +0.119] beats | [+0.010, +0.129] beats |
| WindFM (measured history) vs persistence | MAE | 168 h | +0.174 beats | +0.172 beats | +0.173 | [+0.113, +0.238] beats | [+0.110, +0.242] beats | [+0.108, +0.242] beats |
| WindFM (measured history) vs climatology | MAE | 24 h | +0.227 beats | +0.229 beats | +0.228 | [+0.168, +0.294] beats | [+0.178, +0.297] beats | [+0.194, +0.262] beats |
| WindFM (measured history) vs climatology | MAE | 168 h | +0.067 tie | +0.065 tie | +0.066 | [−0.006, +0.149] tie | [−0.002, +0.135] tie | [−0.016, +0.142] tie |
| WindFM (measured history) vs blend | MAE | 24 h | +0.031 tie | +0.033 tie | +0.032 | [−0.014, +0.083] tie | [−0.004, +0.082] tie | [+0.000, +0.066] beats |
| WindFM (measured history) vs blend | MAE | 168 h | +0.029 tie | +0.027 tie | +0.028 | [−0.042, +0.108] tie | [−0.041, +0.099] tie | [−0.056, +0.107] tie |
| WindFM (measured history) vs blend | RMSE | 24 h | −0.079 loses | −0.078 loses | −0.079 | [−0.122, −0.033] loses | [−0.106, −0.039] loses | [−0.106, −0.047] loses |
| WindFM (measured history) vs blend | RMSE | 168 h | −0.093 loses | −0.094 loses | −0.093 | [−0.138, −0.047] loses | [−0.137, −0.052] loses | [−0.143, −0.053] loses |
| WindFM (measured history) vs climatological distribution | CRPS | 24 h | +0.159 beats | +0.161 beats | +0.160 | [+0.095, +0.220] beats | [+0.090, +0.230] beats | [+0.082, +0.231] beats |
| WindFM (measured history) vs climatological distribution | CRPS | 168 h | +0.011 tie | +0.010 tie | +0.011 | [−0.042, +0.067] tie | [−0.051, +0.078] tie | [−0.056, +0.077] tie |
| App, no forecast-hour weather vs persistence | MAE | 24 h | +0.091 beats | +0.081 tie | +0.086 | [−0.002, +0.157] tie | [+0.022, +0.145] beats | [+0.007, +0.148] beats |
| App, no forecast-hour weather vs persistence | MAE | 168 h | +0.192 beats | +0.188 beats | +0.190 | [+0.119, +0.261] beats | [+0.120, +0.258] beats | [+0.113, +0.258] beats |
| App, no forecast-hour weather vs climatology | MAE | 24 h | +0.243 beats | +0.234 beats | +0.239 | [+0.186, +0.305] beats | [+0.184, +0.312] beats | [+0.188, +0.285] beats |
| App, no forecast-hour weather vs climatology | MAE | 168 h | +0.087 beats | +0.082 beats | +0.085 | [+0.009, +0.167] beats | [+0.023, +0.150] beats | [+0.012, +0.158] beats |
| App, no forecast-hour weather vs blend | MAE | 24 h | +0.051 beats | +0.040 tie | +0.045 | [−0.003, +0.100] tie | [−0.001, +0.104] tie | [−0.015, +0.100] tie |
| App, no forecast-hour weather vs blend | MAE | 168 h | +0.050 tie | +0.044 tie | +0.047 | [−0.028, +0.127] tie | [−0.017, +0.114] tie | [−0.029, +0.124] tie |
| App, no forecast-hour weather vs blend | RMSE | 24 h | −0.056 loses | −0.068 loses | −0.062 | [−0.101, −0.023] loses | [−0.091, −0.028] loses | [−0.098, −0.030] loses |
| App, no forecast-hour weather vs blend | RMSE | 168 h | −0.057 loses | −0.064 loses | −0.061 | [−0.104, −0.014] loses | [−0.091, −0.030] loses | [−0.090, −0.035] loses |
| Weather history (raw) vs measured history | MAE | 24 h | +0.019 tie | +0.006 tie | +0.013 | [−0.039, +0.058] tie | [−0.038, +0.053] tie | [−0.032, +0.052] tie |
| Weather history (raw) vs measured history | MAE | 168 h | +0.022 tie | +0.018 tie | +0.020 | [−0.006, +0.044] tie | [−0.004, +0.040] tie | [−0.006, +0.044] tie |

The full set of comparisons and horizons is in
[`skill_robustness.json`](../outputs/evaluation/seed_check/skill_robustness.json).
The seed-1 runs used torch 2.15 and pandas 3.1.2 (seed 0 of the
measured-history run used torch 2.13 and pandas 3.0.5) and took 93 and
94 min, run in parallel. The seed-1 app file's own `windfm_measured` rows
use the seed-0 measured run; the table above pairs seed 1 with seed 1. A
seed-2 run was started as well and stopped after a few
turbines to keep the wall time down; nothing from it is used.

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

# The app's pipeline on the same windows. Needs the results above (default
# --measured_results); makes one Open-Meteo archive request, cached in
# data/open_meteo/raw/.
python scripts/evaluate_app.py --output_dir outputs/evaluation/app_pipeline_hot2020

# Second sampling seed for both, and the seed / block-length summary
python scripts/evaluate.py --datasets hill_of_towie --n_samples 50 \
    --pred_horizons 24,48,72,168 --origin_stride 720 --seed 1 --device mps \
    --output_dir outputs/evaluation/seed_check/measured_seed1
python scripts/evaluate_app.py --seed 1 --device mps \
    --output_dir outputs/evaluation/seed_check/app_seed1
python scripts/skill_robustness.py \
    --measured outputs/evaluation/baselines_hot2020/results_windfm.json \
               outputs/evaluation/seed_check/measured_seed1/results_windfm.json \
    --app outputs/evaluation/app_pipeline_hot2020/results_app_pipeline.json \
          outputs/evaluation/seed_check/app_seed1/results_app_pipeline.json \
    --output outputs/evaluation/seed_check/skill_robustness.json
```
