# WindSight

WindSight is a web app and API that charts a wind turbine's expected hourly
power output for the next seven days at any location. You pick a point on a
map and a turbine model; WindSight takes the last ten days of weather at that
point from Open-Meteo, converts it into the power that turbine would have
produced, and asks WindFM, a published pretrained model for wind power, to
continue that series for 168 hours. It draws 30 possible futures and charts
their median with 5th–95th and 25th–75th percentile bands.

It has been checked against a year of measured output from one Scottish wind
farm (21 turbines). In short: WindFM's mean absolute error was clearly lower
than persistence's from 2 to 7 days ahead and lower than climatology's up to
3 days ahead. One day ahead its advantage over persistence was small (7% to
9%) and, for the app's own pipeline, not statistically clear. It did not beat
a standard persistence-to-climatology reference, and the app's bands are
too narrow. Details
are in [How well it works](#how-well-it-works) and
[docs/evaluation.md](docs/evaluation.md).

## What comes from where

| Part | Source |
|---|---|
| Forecasting model | [WindFM](https://github.com/shiyu-coder/WindFM) (Shi et al., 2025). The code is a git submodule (`WindFM/`); the weights are downloaded from Hugging Face (`NeoQuasar/WindFM`, `NeoQuasar/WindFM-Tokenizer`). The app uses the published weights as they are; nothing in this repository trains or changes them. |
| Weather and elevation | [Open-Meteo](https://open-meteo.com/) forecast API (past 10 days and the next 7), historical archive API (for the backtest) and elevation API. No API key. |
| Power curves | 6 published curves from the Open Energy Database turbine library (ODbL-1.0), 1 curve fitted here to Hill of Towie SCADA, 6 generic placeholders. See [Available turbines](#available-turbines). |
| Evaluation data | Hill of Towie wind farm open dataset (Zenodo record 22662930, CC-BY-4.0). Not included in the repository. |
| Written for this project | The forecast pipeline (`src/pipeline/predictor.py`), the Open-Meteo client with hub-height wind and air density (`src/api/weather.py`), turbine specs and power-curve handling (`src/data/turbine_db.py`), the FastAPI backend (`api.py`), the Next.js frontend (`frontend/`), the dataset loaders (`src/data/*_loader.py`), the evaluation code (`scripts/evaluate.py`, `scripts/evaluate_app.py`, `src/evaluation/`), the power-curve fit (`scripts/fit_power_curve.py`), the timing script and the tests. |

## How a forecast is made

```
Location (lat/lon) + turbine
  -> Open-Meteo: hourly weather for the past 10 days and the next 7
  -> hub-height wind (power law from 10 m and 80 m wind), air density
  -> history: past hub-height wind through the turbine's power curve = "power"
  -> WindFM: 30 sampled continuations of that history, 168 hours each
  -> each sample clipped to [0, rated power], set to 0 below cut-in / above cut-out
  -> median and 5th/25th/75th/95th percentiles per hour
```

1. **Weather.** `src/api/weather.py` fetches hourly wind at 10 m and 80 m,
   wind direction, 2 m temperature and surface pressure. It extrapolates wind
   to the turbine's hub height with a power law whose exponent comes from the
   10 m and 80 m wind, and computes air density from pressure and temperature.
2. **History.** The app has no measured power for an arbitrary location, so it
   builds one: the hub-height wind of the past hours (240 to 263 of them,
   depending on the time of day) is run through the turbine's power curve.
3. **WindFM.** The model receives six features per past hour (wind speed,
   direction, this synthetic power, air density, temperature, pressure) and
   the timestamps of the next 168 hours. It does **not** receive the weather
   forecast for those hours. It samples 30 futures (temperature 1, top-p 1,
   that is plain sampling without truncation).
4. **Post-processing.** Each sample is clipped to [0, rated power] and set to
   0 in hours where the forecast wind is below cut-in or above cut-out. This
   is the only place where the 7-day weather forecast is used.
5. **Output.** `p50` is the median of the samples in each hour and
   `p5`/`p25`/`p75`/`p95` are the empirical percentiles. Daily energy and
   capacity factor are computed from the hourly median.

The band is the spread of 30 sampled futures, not a calibrated confidence
interval. Even with perfectly calibrated samples, the 5th–95th percentile of
30 samples would contain the outcome only about 84% of the time
(0.9 × 29/31). In the backtest below it held 71–73%.

If the model cannot run (missing weights, import error, weather or inference
failure), `POST /forecast` returns HTTP 503 with the reason and no numbers.
There is no silent fallback. For frontend work without the model, start the
API with `WINDSIGHT_DEMO_MODE=1`: it then returns the Open-Meteo wind forecast
through the power curve with hand-set bands, marked `"source": "demo"`.

## How well it works

All numbers come from files in [`outputs/evaluation/`](outputs/evaluation/);
the method, every table and the caveats are in
[docs/evaluation.md](docs/evaluation.md).

**Data and windows.** Hill of Towie wind farm, Scotland: all 21 Siemens
SWT-2.3-VS-82 turbines (2.3 MW), hourly means of the 2020 SCADA. Each turbine
gets a forecast origin every 30 days, staggered across turbines, giving 216
seven-day windows that start at 216 different times. A window is used only if
all 240 hours of history and 168 hours of target are present. The
climatology and blend baselines are fitted on 2019 only. WindFM draws 50
samples per window (seed 0, Apple MPS); the app's default of 30 is scored from
the first 30 of them.

**Two ways of feeding WindFM.**
- *Measured history*: the turbine's own SCADA (wind, yaw as direction, power,
  density, temperature) for the 240 hours before the origin. This tests the
  model, not the app.
- *App pipeline*: the app's own code path (`scripts/evaluate_app.py`), with
  history built from Open-Meteo archive weather through the power curve, as
  the app does. Open-Meteo returned no archived forecasts for this site in
  2020 (single days were probed), so the forecast-hour wind that the app uses
  to zero calm hours could only be the archive (analysed) wind, which the
  live app does not have. The app row below therefore uses clipping only and
  no weather of the forecast hours.

**Mean absolute error, MW (share of the 2.3 MW rating), 216 windows:**

| Method | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|
| WindFM on measured turbine history | 0.445 (19.3%) | 0.485 (21.1%) | 0.503 (21.9%) | 0.534 (23.2%) |
| **App pipeline: WindFM on weather-derived history** | **0.436 (18.9%)** | **0.482 (20.9%)** | **0.503 (21.9%)** | **0.522 (22.7%)** |
| Persistence (last measured hour, repeated) | 0.479 (20.8%) | 0.557 (24.2%) | 0.600 (26.1%) | 0.646 (28.1%) |
| Climatology (turbine's 2019 mean) | 0.576 (25.0%) | 0.573 (24.9%) | 0.575 (25.0%) | 0.572 (24.9%) |
| Persistence-to-climatology blend | 0.459 (20.0%) | 0.504 (21.9%) | 0.527 (22.9%) | 0.549 (23.9%) |
| Weather only: archive wind of the forecast hours through the power curve (upper bound, not a forecast) | 0.251 (10.9%) | 0.250 (10.9%) | 0.251 (10.9%) | 0.250 (10.9%) |

**Root mean squared error, MW:**

| Method | 24 h | 48 h | 72 h | 168 h |
|---|---|---|---|---|
| WindFM on measured turbine history | 0.636 | 0.683 | 0.703 | 0.738 |
| **App pipeline: WindFM on weather-derived history** | **0.622** | **0.677** | **0.698** | **0.714** |
| Persistence | 0.710 | 0.792 | 0.840 | 0.884 |
| Climatology (2019 mean) | 0.698 | 0.698 | 0.702 | 0.697 |
| Persistence-to-climatology blend | 0.589 | 0.634 | 0.658 | 0.675 |
| Weather only (upper bound, not a forecast) | 0.392 | 0.386 | 0.387 | 0.389 |

The blend is a standard reference for wind power forecasts
(climatology + ρ(k) × (last value − climatology), with ρ(k) the lag-k
autocorrelation of the turbine's 2019 power). The weather-only row uses
analysed wind of the forecast hours, which no forecast has; a real 1–7 day
wind forecast would be expected to do worse.

**What this shows** (skill = 1 − error of WindFM / error of the reference;
95% block-bootstrap intervals over forecast windows):

- **Against persistence:** WindFM on measured history had a 7.2% lower MAE at
  24 h (95% CI 0.2% to 13.5%) and 17.4% lower at 168 h. A second sampling
  seed gave 7.4% at 24 h; pooled over both seeds the 24 h result is 7.3%
  (0.7% to 13.3%). The app pipeline was 19.2% lower at 168 h. At 24 h it was
  9.1% lower (0.2% to 16.4%), but that is not robust: the second seed gave
  8.1% with an interval including 0, and both seeds pooled give 8.6%
  (−0.2% to 15.7%).
- **Against climatology:** 22.7% lower MAE at 24 h for WindFM on measured
  history; at 168 h the MAE difference is a tie and its RMSE is 5.9% higher.
- **Against the blend:** no significant MAE difference at any horizon for
  WindFM on measured history, and an RMSE 7% to 9% *higher* at every horizon.
  The app pipeline's 24 h MAE was 5.1% lower than the blend's, with an
  interval that touches 0 (0.0% to 10.6%) and a tie with the second seed;
  its RMSE was 6% to 7% higher at every horizon.
- **Weather-derived vs measured history:** no significant MAE difference
  (skill +0.019, 95% CI −0.037 to +0.068 at 24 h). Conditions favoured the
  weather history: the power curve was fitted to this farm's 2019 SCADA and
  the history is archive weather, not the live forecast API.
- **Bands:** WindFM's 5th–95th percentile band on measured history held
  82.7% (24 h) to 86.0% (168 h) of measured hours, against 86.5% expected for
  a calibrated 50-sample band. The app's band at its default 30 samples held
  70.6% to 72.8%, against about 84% expected: too narrow.
- **Where the information is:** putting the analysed wind of the forecast
  hours through the power curve halves the error. WindFM, as the app uses it,
  only continues the recent past; the obvious next step is to give it the
  weather forecast.

## Limitations

- **One wind farm, one year.** Accuracy has been checked only at Hill of Towie
  in 2020, with one turbine model and one weather grid cell for all 21
  turbines. The app runs for any location Open-Meteo covers, but its accuracy
  elsewhere is unknown.
- **Conditions favour the app in the backtest.** The SWT-2.3-VS-82 power
  curve was fitted on 2019 SCADA from the same turbines (out-of-sample only in
  time). The history is archive (analysis) weather, which can include
  observations made shortly after each hour; the live app uses the forecast
  API's past days. At other sites the app uses a published or generic curve.
- **The comparison of the two histories is tilted towards the weather
  history**: the measured-history input averages the yaw position into hours
  as plain numbers, so hours that straddle north get a wrong direction.
- **Sampling noise is not in the intervals.** The 95% intervals cover the
  choice of windows only. A second sampling seed changed WindFM's MAE skills
  on measured history by at most 0.002 and the app pipeline's by up to
  0.011, enough to turn the app's marginal 24 h wins into ties
  ([docs/evaluation.md](docs/evaluation.md#sampling-noise-and-bootstrap-block-length)).
  Only two seeds were run.
- **The 7-day weather forecast is not a model input.** It is used only to set
  power to 0 at calm or storm hours. In the backtest this step lowered MAE by
  5–6%, but only because it used analysed wind, so that gain is optimistic.
- **Bands are too narrow** (71–73% where about 84% is expected), and the
  forecast loses to the persistence-to-climatology blend on RMSE.
- **Six of the 13 power curves are generic placeholders**, not manufacturer
  curves, and the rotor diameters, hub heights and cut-out speeds in
  `data/turbine_specs.json` have no cited source.
- **Response time.** One forecast takes about 9 s on an Apple M5 Pro (MPS) and
  about 28 s on its CPU. The `/forecast` endpoint is `async` but calls the
  blocking model, so the server handles one forecast at a time.
- **Frontend.** The charts do not yet show the number of samples or the demo
  label; the API response carries both.

## Quick start

### Prerequisites

- Python 3.11+
- Node.js 18+
- About 2 GB of disk space (model weights and dependencies)

### 1. Clone

```bash
git clone --recurse-submodules https://github.com/AlpYazici/windsight.git
cd windsight
```

### 2. Download the model weights

The WindFM weights are not in the repository. Download them from Hugging Face:

```bash
mkdir -p models/windfm models/windfm-tokenizer

# Model (~16 MB)
huggingface-cli download NeoQuasar/WindFM --local-dir models/windfm

# Tokenizer (~15 MB)
huggingface-cli download NeoQuasar/WindFM-Tokenizer --local-dir models/windfm-tokenizer
```

### 3. Install the Python dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # only for running the tests
```

### 4. Start the API

```bash
uvicorn api:app --port 8000
```

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev -- -p 3001
```

Open http://localhost:3001 in your browser.

## Usage

### Web interface

1. Search for a city or click on the map to select a location
2. Choose a turbine model from the dropdown (13 models)
3. Click **Generate Forecast**
4. The chart shows the median of the sampled WindFM forecasts (30 by default)
   with their 5th–95th and 25th–75th percentile bands

### API

```bash
# Health check
curl http://localhost:8000/health

# List available turbines
curl http://localhost:8000/turbines

# Generate forecast
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"lat": 55.95, "lon": -3.19, "turbine_model": "Vestas V90"}'
```

`/health` reports `pipeline_available` and `pipeline_error`. The forecast
response includes:
- 168 hourly values in kW: `p50` (repeated as `power_kw`) and
  `p5`/`p25`/`p75`/`p95`, computed as described in
  [How a forecast is made](#how-a-forecast-is-made)
- daily energy (MWh) and capacity factor, both from the hourly median
- location metadata (elevation)
- `n_samples` and `band_method`, a sentence stating how the numbers were
  obtained
- `source` (`"windfm"`, or `"demo"` in demo mode) and `notice` (demo mode
  only). In demo mode `n_samples` is null and `band_method` says the bands
  are hand-set.

### Sample count and response time

`WINDSIGHT_SAMPLE_COUNT` sets how many futures are sampled per forecast
(default 30, minimum 20); from Python, pass `predict(..., sample_count=N)`.
One 7-day forecast for Hill of Towie (SWT-2.3-VS-82) on an Apple M5 Pro, with
weather fetched once and 8 repeats per row, measured with
`scripts/time_app_forecast.py`
([`outputs/evaluation/app_bands/`](outputs/evaluation/app_bands/)):

| Samples | Time per forecast, MPS (median) | 7-day energy: SD between repeats | Median line: SD between repeats (hourly mean) | 5–95% band coverage if perfectly calibrated |
|---|---|---|---|---|
| 20 | 6.9 s | 14.0 MWh (10%) | 266 kW | 81% |
| **30** | **9.3 s** | **11.5 MWh (9%)** | **192 kW** | **84%** |
| 40 | 11.8 s | 11.1 MWh (8%) | 166 kW | 86% |
| 50 | 14.3 s | 11.0 MWh (8%) | 160 kW | 86.5% |
| 100 | 28.4 s | 8.2 MWh (6%) | 123 kW | 88% |

- **Why 30:** it is the largest multiple of 10 that keeps a forecast under
  10 s on this machine. Each extra sample costs about 0.25 to 0.28 s. The
  first forecast after start-up took 1.5 to 1.8 s longer.
- **What fewer samples cost:** the band and the median move more between two
  runs on identical inputs. With 30 samples, the 7-day energy differed
  between repeats by 11.5 MWh (SD), about 9% of the mean. With 8 repeats,
  each SD in the table is itself uncertain by roughly a quarter.
- **Sampling speed:** samples are drawn 50 per forward pass. In passes of 10
  (the earlier setting), 30 samples took 13.0 s and 50 took 21.3 s.
- **On CPU** (same machine), 30 samples took 27.7 s and 50 took 45.0 s, about
  3 times slower than MPS. The device is chosen automatically: MPS if
  available, then CUDA, then CPU.

### Python

```python
from src.pipeline.predictor import predict

result = predict(lat=55.95, lon=-3.19, turbine_model="Vestas V90")
print(f"Capacity factor: {result.capacity_factor:.1%}")
print(f"7-day energy: {sum(result.daily_energy_mwh):.1f} MWh")
```

## WindFM

[WindFM](https://github.com/shiyu-coder/WindFM) (Shi et al., 2025) is an
8.1M-parameter model for wind power: a BSQ tokenizer (3.96M parameters) and
an autoregressive transformer (4.1M parameters). It takes six features per
hour (wind speed in m/s, wind direction in degrees, power in MW, air density
in kg/m³, temperature in K, pressure in Pa), normalises each input window by
its own mean and spread, accepts up to 512 hours of context and generates the
future token by token. WindSight uses it with temperature 1 and top-p 1.

## Available turbines

13 turbine models. Each power curve is labelled with where it comes from
(`power_curve_type` in `data/turbine_specs.json` and in `GET /turbines`):

| Manufacturer | Model | Rated Power | Rotor | Hub Height | Power curve |
|-------------|-------|-------------|-------|------------|-------------|
| Enercon | E-126 EP4 | 4,200 kW | 127 m | 135 m | Published (oedb) |
| GE | 1.5sle | 1,500 kW | 77 m | 80 m | Generic placeholder |
| GE | 2.5-120 | 2,500 kW | 120 m | 85 m | Published (oedb) |
| Goldwind | GW121/2500 | 2,500 kW | 121 m | 90 m | Generic placeholder |
| Nordex | N100/2500 | 2,500 kW | 100 m | 75 m | Published (oedb) |
| Senvion | MM82 | 2,050 kW | 82 m | 59 m | Generic placeholder |
| Senvion | MM92 | 2,050 kW | 92.5 m | 78.5 m | Published (oedb) |
| Siemens | SWT-2.3-93 | 2,300 kW | 93 m | 80 m | Generic placeholder |
| Siemens | SWT-2.3-VS-82 | 2,300 kW | 82 m | 59 m | Empirical (Hill of Towie SCADA) |
| Sinovel | SL1500/82 | 1,500 kW | 82 m | 70 m | Generic placeholder |
| Vestas | V90-2.0 | 2,000 kW | 90 m | 80 m | Published (oedb) |
| Vestas | V110-2.0 | 2,000 kW | 110 m | 80 m | Generic placeholder |
| Vestas | V126-3.45 | 3,450 kW | 126 m | 87 m | Published (oedb) |

- **Published (oedb)**: curves from the Open Energy Database wind turbine
  library (compiled from manufacturer and third-party data sheets), as
  redistributed by windpowerlib. The six rows used are vendored in
  `data/power_curves/` under their own licence, ODbL-1.0 ((c) Reiner Lemoine
  Institut).
- **Empirical**: method-of-bins fit to the 2019 10-minute SCADA of the 21 Hill
  of Towie turbines (CC-BY-4.0), made with `scripts/fit_power_curve.py`. Its
  wind speed is the nacelle anemometer, so the curve is site- and
  sensor-specific. On the 2020 normal-operation 10-minute records (nacelle
  wind), its mean power is within +0.4% of the measured mean; a published
  SWT-2.3-82 curve (renewables.ninja VWF, used for comparison only because it
  may not be redistributed) is 2.7% low, and the generic cubic this repository
  used before is 28% low
  (`outputs/evaluation/power_curve_hot/fit_swt23vs82.json`).
- **Generic placeholder**: no public, redistributable curve was found. These
  are `rated × ((v − cut-in) / (rated speed − cut-in))³` up to rated speed and
  flat to cut-out; they are not manufacturer curves, and their cut-in, rated
  and cut-out speeds are unverified.

Power is zero below cut-in and above cut-out. Sources, licences, retrieval
dates and the rules used to set cut-in and rated speeds are in
`data/power_curves/README.md`.

## Reproducing the evaluation

The Hill of Towie zips (Zenodo record 22662930) go in
`data/hill_of_towie/raw/` (`hot_2020.zip` and `hot_metadata.csv`) and
`data/hill_of_towie/raw/2019/2019.zip`; both folders are git-ignored.

```bash
python -m src.data.hot_loader
python -m src.data.hot_loader --zips data/hill_of_towie/raw/2019/2019.zip --out reference.parquet

# WindFM on measured history, 216 windows (about 50 min on an M5 Pro)
python scripts/evaluate.py --datasets hill_of_towie --n_samples 50 \
    --pred_horizons 24,48,72,168 --origin_stride 720 --seed 0 --device mps \
    --output_dir outputs/evaluation/baselines_hot2020

# The app's pipeline on the same windows (one Open-Meteo archive request, cached)
python scripts/evaluate_app.py --output_dir outputs/evaluation/app_pipeline_hot2020
```

Each result file stores the exact command that produced it. The full list,
including the seed re-runs, is in [docs/evaluation.md](docs/evaluation.md).

Earlier versions of this README reported a 24 h MAE of 0.323 MW and 89.6%
band coverage for Hill of Towie, and a table for the SDWPF dataset. Those
numbers came from an older protocol (5 turbines, 50 windows per horizon) that
the current scripts no longer run; on those windows persistence was also much
easier to beat. They are kept in `outputs/evaluation/results_windfm.json` and
explained in [docs/evaluation.md](docs/evaluation.md).

## Fine-tuning scripts

`src/training/` has scripts for full and LoRA fine-tuning of WindFM on
processed parquet data (the examples below use SDWPF). The app does not use
them, no fine-tuned model is part of the evaluation above, and both scripts
still default to `--device mps`.

```bash
python -m src.training.finetune \
  --train_data data/sdwpf/processed/train.parquet \
  --val_data data/sdwpf/processed/val.parquet \
  --output_dir outputs/finetuned

python -m src.training.finetune_lora \
  --train_data data/sdwpf/processed/train.parquet \
  --val_data data/sdwpf/processed/val.parquet \
  --rank 8 --alpha 16 --output_dir outputs/lora
```

## Project structure

```
windsight/
├── api.py                    # FastAPI backend
├── frontend/                 # Next.js + React frontend
│   └── src/
│       ├── app/page.tsx      # Main dashboard
│       ├── components/       # Map, charts, selectors
│       └── lib/              # API client, types
├── src/
│   ├── api/weather.py        # Open-Meteo client, hub-height wind, air density
│   ├── data/turbine_db.py    # Turbine specs and power-curve lookup
│   ├── data/*_loader.py      # SCADA loaders (Hill of Towie, SDWPF, Kelmarsh, Penmanshiel)
│   ├── models/windfm_wrapper.py  # WindFM inference wrapper, device choice
│   ├── pipeline/predictor.py # End-to-end forecast pipeline
│   ├── training/             # Fine-tuning scripts (not used by the app)
│   └── evaluation/           # Metrics, block bootstrap, naive baselines
├── scripts/evaluate.py       # WindFM on measured history vs naive baselines
├── scripts/evaluate_app.py   # Backtest of the app's weather-driven pipeline
├── scripts/skill_robustness.py  # Skill across sampling seeds and bootstrap block lengths
├── scripts/fit_power_curve.py   # Empirical SWT-2.3-VS-82 curve from Hill of Towie SCADA
├── scripts/time_app_forecast.py # Forecast time and band repeatability vs sample count
├── data/turbine_specs.json   # 13 turbine specs, curve type and source per turbine
├── data/power_curves/        # Vendored oedb curves (ODbL-1.0) and source notes
├── docs/evaluation.md        # Evaluation method, all result tables, caveats
├── outputs/evaluation/       # Saved results, each with the command that made it
├── WindFM/                   # WindFM model code (git submodule)
└── models/                   # Model weights (not in the repository)
```

## Data sources

| Dataset | Turbines | Location | Source | Used here |
|---------|----------|----------|--------|-----------|
| Hill of Towie | 21 × Siemens SWT-2.3-VS-82 | Scotland | Zenodo record 22662930 (CC-BY-4.0) | Evaluation (2020), baselines and power-curve fit (2019) |
| SDWPF | 134 × Sinovel 1.5 MW | China | Baidu KDD Cup 2022 | Loader and fine-tuning examples; not evaluated here |
| Kelmarsh | 6 × Senvion MM92 | England | Zenodo | Loader; not evaluated here |
| Penmanshiel | 14 × Senvion MM82 | Scotland | Zenodo | Loader; not evaluated here |

None of these datasets is included in the repository.

## License

MIT, except `data/power_curves/oedb_*.csv`, which are ODbL-1.0
((c) Reiner Lemoine Institut); see `data/power_curves/README.md`. The WindFM
submodule has its own MIT licence; the weights are distributed by their
authors on Hugging Face.
