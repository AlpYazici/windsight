# WindSight

Wind power generation forecasting for any location worldwide, powered by the [WindFM](https://github.com/shiyu-coder/WindFM) foundation model.

Given a coordinate and a turbine model, WindSight fetches real-time weather data from Open-Meteo, generates a synthetic power history from the turbine's power curve, runs probabilistic autoregressive inference through WindFM, and returns a 7-day hourly power forecast with confidence intervals.

## Architecture

```
Location (lat/lon) + Turbine selection
  -> Open-Meteo API (10-day history + 7-day forecast)
  -> Synthetic power history via turbine power curve
  -> WindFM inference (autoregressive, probabilistic)
  -> Post-processing (cut-in/cut-out, capacity limits)
  -> FastAPI backend + React frontend
```

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- ~2 GB disk space (model weights + dependencies)

### 1. Clone

```bash
git clone --recurse-submodules https://github.com/AlpYazici/windsight.git
cd windsight
```

### 2. Download Model Weights

WindFM weights are not included in the repository. Download them from HuggingFace:

```bash
mkdir -p models/windfm models/windfm-tokenizer

# Model (~16 MB)
huggingface-cli download NeoQuasar/WindFM --local-dir models/windfm

# Tokenizer (~15 MB)
huggingface-cli download NeoQuasar/WindFM-Tokenizer --local-dir models/windfm-tokenizer
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the API

```bash
uvicorn api:app --port 8000
```

### 5. Start the Frontend

```bash
cd frontend
npm install
npm run dev -- -p 3001
```

Open http://localhost:3001 in your browser.

## Usage

### Web Interface

1. Search for a city or click on the map to select a location
2. Choose a turbine model from the dropdown (13 models available)
3. Click **Generate Forecast**
4. View the 7-day hourly power forecast: the median of sampled WindFM forecasts (30 by default) with their 5th-95th and 25th-75th percentile bands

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

If the model cannot run (missing weights, import error, weather or inference failure), `POST /forecast` returns HTTP 503 with the reason and no forecast; `/health` reports `pipeline_available` and `pipeline_error`. For frontend work without the model, start the API with `WINDSIGHT_DEMO_MODE=1`: `/forecast` then skips WindFM and returns the Open-Meteo wind forecast run through the power curve with hand-set bands, marked `"source": "demo"` with a `notice`. Demo mode is off by default.

The forecast response includes:
- 168 hourly timesteps (kW): `p50` (repeated as `power_kw`) is the median and `p5`/`p25`/`p75`/`p95` are the empirical percentiles of `n_samples` sampled WindFM forecasts. Before the percentiles are taken, each sample is clipped to [0, rated power] and set to 0 where the forecast wind is below cut-in or above cut-out.
- Daily energy production (MWh) and capacity factor, both computed from the hourly median
- Location metadata (elevation)
- `n_samples` and `band_method`, a sentence stating how the numbers above were obtained
- `source` (`"windfm"`, or `"demo"` in demo mode) and `notice` (set only in demo mode). In demo mode `n_samples` is null and `band_method` says the bands are hand-set.

#### Sample count and response time

`WINDSIGHT_SAMPLE_COUNT` sets how many futures are sampled per forecast (default 30, minimum 20); from Python, pass `predict(..., sample_count=N)`. One 7-day forecast for Hill of Towie (SWT-2.3-VS-82) on an Apple M5 Pro, with weather fetched once and 8 repeats per row, measured with `scripts/time_app_forecast.py` ([`outputs/evaluation/app_bands/`](outputs/evaluation/app_bands/)):

| Samples | Time per forecast, MPS (median) | 7-day energy: SD between repeats | Median line: SD between repeats (hourly mean) | 5–95% band coverage if perfectly calibrated |
|---|---|---|---|---|
| 20 | 6.9 s | 14.0 MWh (10%) | 266 kW | 81% |
| **30** | **9.3 s** | **11.5 MWh (9%)** | **192 kW** | **84%** |
| 40 | 11.8 s | 11.1 MWh (8%) | 166 kW | 86% |
| 50 | 14.3 s | 11.0 MWh (8%) | 160 kW | 86.5% |
| 100 | 28.4 s | 8.2 MWh (6%) | 123 kW | 88% |

- **Why 30:** it is the largest multiple of 10 that keeps a forecast under 10 s on this machine. Each extra sample costs about 0.25 to 0.28 s. The first forecast after start-up took 1.5 to 1.8 s longer.
- **What fewer samples cost:** the band and the median move more between two runs on identical inputs. With 30 samples, the 7-day energy differed between repeats by 11.5 MWh (SD), about 9% of the mean. With 8 repeats, each SD in the table is itself uncertain by roughly a quarter.
- **What the band is:** the 5th to 95th percentile of N samples, not a 90% interval. Even if WindFM's samples were perfectly calibrated, that band would contain the outcome only about 0.9 × (N − 1) / (N + 1) of the time.
- **Sampling speed:** samples are drawn 50 per forward pass. In passes of 10 (the earlier setting), 30 samples took 13.0 s and 50 took 21.3 s.
- **On CPU** (same machine), 30 samples took 27.7 s and 50 took 45.0 s.
- **Checked against measured output, and too narrow:** in a backtest of this pipeline on Hill of Towie 2020 (216 windows, with Open-Meteo archive weather in place of live forecasts), the 5th–95th percentile band at the default 30 samples held the measured output 71–73% of the time. A calibrated 30-sample band would hold it about 84% of the time. The median's error matched WindFM run on measured turbine history. See [docs/evaluation.md](docs/evaluation.md#the-apps-own-pipeline-against-measured-output).

### Python

```python
from src.pipeline.predictor import predict

result = predict(lat=55.95, lon=-3.19, turbine_model="Vestas V90")
print(f"Capacity factor: {result.capacity_factor:.1%}")
print(f"7-day energy: {sum(result.daily_energy_mwh):.1f} MWh")
```

## WindFM Model

WindSight uses [WindFM](https://github.com/shiyu-coder/WindFM) (Shi et al., 2025), an 8.1M parameter foundation model for wind power forecasting.

- **Architecture**: BSQ tokenizer (3.96M params) + autoregressive Transformer (4.1M params)
- **Input**: 6 features per timestep — wind speed (m/s), wind direction (deg), power (MW), air density (kg/m3), temperature (K), pressure (Pa)
- **Normalization**: Per-window z-score (automatic)
- **Context**: Up to 512 hourly timesteps
- **Inference**: Autoregressive token-by-token generation with nucleus sampling
- **Device**: Supports CPU, CUDA, and Apple Silicon MPS (2.6x faster than CPU). The device is chosen automatically: MPS if available, then CUDA, then CPU (`scripts/evaluate.py --device` overrides it)

The model is used **zero-shot** — no fine-tuning required. It generalizes to any location worldwide using weather data from Open-Meteo.

## Evaluation

Evaluated on held-out datasets not seen during WindFM's original training:

### Hill of Towie (Scotland, 21 x Siemens SWT-2.3, 2020)

| Horizon | MAE (MW) | RMSE (MW) | R² | CRPS | Cov90 |
|---------|----------|-----------|------|------|-------|
| 24h | 0.323 | 0.460 | 0.578 | 0.231 | 89.6% |
| 48h | 0.387 | 0.535 | 0.382 | 0.275 | 89.7% |
| 72h | 0.429 | 0.602 | 0.308 | 0.303 | 89.1% |
| 168h | 0.506 | 0.683 | 0.200 | 0.345 | 87.3% |

### SDWPF (China, 134 x Sinovel 1.5MW, 2020-2021)

| Horizon | MAE (MW) | RMSE (MW) | R² | CRPS | Cov90 |
|---------|----------|-----------|------|------|-------|
| 24h | 0.264 | 0.387 | 0.107 | 0.186 | 77.2% |
| 48h | 0.245 | 0.388 | 0.061 | 0.179 | 78.7% |
| 72h | 0.244 | 0.392 | -0.139 | 0.179 | 83.7% |
| 168h | 0.243 | 0.415 | -0.147 | 0.186 | 83.6% |

*SDWPF R² is low because 37% of timesteps have zero power output and 57% are below 0.1 MW — typical for wind data with frequent low-wind periods.*

## Available Turbines

13 turbine models. Each power curve is labelled with where it comes from (`power_curve_type` in `data/turbine_specs.json` and in `GET /turbines`):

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

- **Published (oedb)**: curves from the Open Energy Database wind turbine library (compiled from manufacturer and third-party data sheets), as redistributed by windpowerlib. The six rows used are vendored in `data/power_curves/` under their own licence, ODbL-1.0 ((c) Reiner Lemoine Institut).
- **Empirical**: method-of-bins fit to the 2019 10-minute SCADA of the 21 Hill of Towie turbines (CC-BY-4.0), made with `scripts/fit_power_curve.py`. Its wind speed is the nacelle anemometer, so the curve is site- and sensor-specific. Applied to the 2020 records' nacelle wind speeds, it gets the mean power within +0.4% of the measured mean; a published SWT-2.3-82 curve (renewables.ninja VWF, used for comparison only because it may not be redistributed) is 2.7% low, and the generic cubic this repository used before is 28% low (`outputs/evaluation/power_curve_hot/fit_swt23vs82.json`).
- **Generic placeholder**: no public, redistributable curve was found. These are `rated × ((v − cut-in) / (rated speed − cut-in))³` up to rated speed and flat to cut-out; they are not manufacturer curves, and their cut-in, rated and cut-out speeds are unverified.

Power is zero below cut-in and above cut-out. Rotor diameters, hub heights and cut-out speeds come from the original specs file and have no cited source. Sources, licences, retrieval dates and the rules used to set cut-in and rated speeds are in `data/power_curves/README.md`.

## Project Structure

```
windsight/
├── api.py                    # FastAPI backend
├── frontend/                 # Next.js + React frontend
│   └── src/
│       ├── app/page.tsx      # Main dashboard
│       ├── components/       # Map, charts, selectors
│       └── lib/              # API client, types
├── src/
│   ├── api/weather.py        # Open-Meteo client
│   ├── data/turbine_db.py    # Turbine specs and power-curve lookup
│   ├── models/windfm_wrapper.py  # WindFM inference wrapper
│   ├── pipeline/
│   │   ├── predictor.py      # End-to-end prediction pipeline
│   │   └── synthetic_power.py
│   ├── training/             # Fine-tuning scripts (optional)
│   └── evaluation/metrics.py # MAE, RMSE, CRPS, calibration
├── scripts/evaluate.py       # Cross-geography evaluation
├── scripts/evaluate_app.py   # Backtest of the app's weather-driven pipeline against measured output
├── scripts/fit_power_curve.py  # Empirical SWT-2.3-VS-82 curve from Hill of Towie SCADA
├── scripts/time_app_forecast.py  # App forecast time and band repeatability vs sample count
├── data/turbine_specs.json   # 13 turbine specs, curve type and source per turbine
├── data/power_curves/        # Vendored oedb curves (ODbL-1.0) and source notes
├── WindFM/                   # WindFM model code (submodule)
└── models/                   # Model weights (not in repo)
```

## Data Sources

- **Weather**: [Open-Meteo](https://open-meteo.com/) — free, no API key required
- **Model**: [WindFM](https://huggingface.co/NeoQuasar/WindFM) — pre-trained foundation model
- **Turbine power curves**: Open Energy Database wind turbine library (6 models, ODbL-1.0), an empirical fit to Hill of Towie SCADA (1 model, CC-BY-4.0 data) and generic placeholders (6 models); see [Available Turbines](#available-turbines)

### Training/Evaluation Datasets (not included)

| Dataset | Turbines | Location | Source |
|---------|----------|----------|--------|
| SDWPF | 134 x Sinovel 1.5MW | China | Baidu KDD Cup 2022 |
| Kelmarsh | 6 x Senvion MM92 | England | Zenodo |
| Penmanshiel | 14 x Senvion MM82 | Scotland | Zenodo |
| Hill of Towie | 21 x Siemens SWT-2.3 | Scotland | Zenodo |

## Fine-Tuning (Optional)

WindSight includes scripts for fine-tuning WindFM on custom datasets:

```bash
# Full fine-tuning
python -m src.training.finetune \
  --train_data data/sdwpf/processed/train.parquet \
  --val_data data/sdwpf/processed/val.parquet \
  --output_dir outputs/finetuned

# LoRA fine-tuning (fewer parameters, preserves base model)
python -m src.training.finetune_lora \
  --train_data data/sdwpf/processed/train.parquet \
  --val_data data/sdwpf/processed/val.parquet \
  --rank 8 --alpha 16 --output_dir outputs/lora
```

**Note**: In our experiments, the zero-shot model performed comparably to fine-tuned variants. Full fine-tuning degraded performance due to teacher-forcing / autoregressive mismatch. LoRA showed marginal improvement (+2% R² on Hill of Towie 24h) but the difference is within noise.

## License

MIT
