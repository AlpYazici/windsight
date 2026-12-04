"""Time one 7-day app forecast (src.pipeline.predictor.predict) at several sample
counts and measure how much the band moves between repeated runs.

The weather is fetched once through the app's own fetch_weather and reused, so
every run sees the same inputs; that fetch is timed and reported separately.
Everything else runs as in the app, including loading the model inside predict()
and the live elevation lookup. The first call is a warm-up and is reported as
the cold-start time, not counted in the statistics.

Usage (from the repository root):
    python scripts/time_app_forecast.py --output outputs/evaluation/app_bands/latency_mps.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.weather import fetch_weather  # noqa: E402
from src.data.turbine_db import get_turbine  # noqa: E402
from src.models import windfm_wrapper as W  # noqa: E402
from src.pipeline import predictor as P  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _timed_predict(args, n: int, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    peak, stop = [0], threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], torch.mps.driver_allocated_memory())
            time.sleep(0.02)

    poller = threading.Thread(target=poll) if device == "mps" else None
    if poller:
        poller.start()
    t0 = time.perf_counter()
    result = P.predict(args.lat, args.lon, args.turbine, sample_count=n)
    seconds = time.perf_counter() - t0
    if poller:
        stop.set()
        poller.join()
    return {
        "seconds": seconds,
        "peak_mps_driver_mb": round(peak[0] / 2**20) if poller else None,
        "origin": result.timestamps[0],
        "q": {k: np.array(result.power_kw[k]) for k in ("P5", "P50", "P95")},
        "energy_7d_mwh": float(sum(result.daily_energy_mwh)),
    }


def _summarise(n: int, runs: list[dict]) -> dict:
    times = [r["seconds"] for r in runs]
    out = {
        "n_samples": n,
        "repeats": len(runs),
        "seeds": [r["seed"] for r in runs],
        "seconds": [round(t, 2) for t in times],
        "seconds_median": round(float(np.median(times)), 2),
        "seconds_min": round(min(times), 2),
        "seconds_max": round(max(times), 2),
        "peak_mps_driver_mb": max((r["peak_mps_driver_mb"] or 0) for r in runs) or None,
        "origins": sorted({r["origin"] for r in runs}),
    }
    if len(out["origins"]) != 1 or len(runs) < 2:
        out["band_repeatability"] = None  # inputs changed between runs (hour boundary)
        return out
    q = {k: np.stack([r["q"][k] for r in runs]) for k in ("P5", "P50", "P95")}
    width = q["P95"] - q["P5"]
    sd = {k: float(np.mean(np.std(v, axis=0, ddof=1))) for k, v in q.items()}
    energy = [r["energy_7d_mwh"] for r in runs]
    out["band_repeatability"] = {
        "mean_p5_p95_width_kw": round(float(width.mean()), 1),
        "between_run_sd_kw_mean_over_hours": {k: round(v, 1) for k, v in sd.items()},
        "between_run_sd_p95_over_mean_width": round(sd["P95"] / float(width.mean()), 4),
        "between_run_sd_p5_over_mean_width": round(sd["P5"] / float(width.mean()), 4),
        "energy_7d_mwh_mean": round(float(np.mean(energy)), 2),
        "energy_7d_mwh_between_run_sd": round(float(np.std(energy, ddof=1)), 2),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=57.5058, help="Default: Hill of Towie.")
    parser.add_argument("--lon", type=float, default=-3.0684)
    parser.add_argument("--turbine", default="Siemens SWT-2.3-VS-82")
    parser.add_argument("--sample_counts", default="20,30,40,50,100")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=W.WindFMWrapper._SAMPLES_PER_BATCH,
                        help="Samples per WindFM forward pass.")
    parser.add_argument("--device", default="auto", help="auto (as the app), mps, cuda or cpu.")
    parser.add_argument("--seed", type=int, default=0, help="Run i uses seed + i.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    counts = [int(c) for c in args.sample_counts.split(",")]
    device = W.select_device(args.device)
    W.WindFMWrapper._SAMPLES_PER_BATCH = args.batch_size

    spec = get_turbine(args.turbine)
    t0 = time.perf_counter()
    weather = fetch_weather(args.lat, args.lon, history_days=P.HISTORY_DAYS, hub_height=spec.hub_height_m)
    fetch_s = time.perf_counter() - t0

    results, seed = [], args.seed
    with mock.patch.object(P, "fetch_weather", return_value=weather), \
            mock.patch.object(W, "select_device", return_value=device):
        cold = _timed_predict(args, counts[0], seed, device)
        seed += 1
        print(f"cold start (N={counts[0]}): {cold['seconds']:.2f} s", flush=True)
        for n in counts:
            runs = []
            for _ in range(args.repeats):
                run = _timed_predict(args, n, seed, device)
                run["seed"] = seed
                seed += 1
                runs.append(run)
            summary = _summarise(n, runs)
            print(json.dumps(summary), flush=True)
            results.append(summary)

    chip = ""
    if sys.platform == "darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    record = {
        "command": "python " + " ".join(sys.argv),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "what_is_timed": "src.pipeline.predictor.predict() for one 168-hour forecast: model load, "
                         "feature preparation, WindFM sampling, post-processing, live elevation "
                         "lookup. Weather is fetched once and reused (fetch time below).",
        "location": {"lat": args.lat, "lon": args.lon},
        "turbine": args.turbine,
        "device": device,
        "samples_per_forward_pass": args.batch_size,
        "temperature": P.TEMPERATURE,
        "top_p": P.TOP_P,
        "context_hours_at_cold_start": int((weather["time"] < pd.Timestamp(cold["origin"])).sum()),
        "weather_fetch_seconds": round(fetch_s, 2),
        "cold_start": {"n_samples": counts[0], "seconds": round(cold["seconds"], 2)},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "machine": platform.machine(),
            "chip": chip,
            "os": platform.platform(),
        },
        "results": results,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
