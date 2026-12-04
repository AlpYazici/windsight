#!/usr/bin/env python3
"""
Evaluation runner for the WindSight project.

Evaluates a WindFM model (zero-shot or fine-tuned) across multiple datasets
and prediction horizons, producing deterministic + probabilistic metrics, and
scores the same windows with naive baselines (persistence, climatology and
the persistence-to-climatology blend in src/evaluation/baselines.py).

Protocol: for every turbine, forecast origins lie on a grid every
--origin_stride hours, shifted per turbine so the turbines cover different
weeks. A window is used only if all lookback + max(horizon) hours are present.
WindFM forecasts max(horizon) hours once per window; shorter horizons score the
first h hours of that forecast (sampling and decoding in WindFM are causal, so
these hours have the same distribution as an h-hour run). Skill confidence intervals come from a block
bootstrap over BOOTSTRAP_BLOCK_HOURS blocks of forecast origins.

Usage examples:
    # Zero-shot evaluation on all datasets
    python3 scripts/evaluate.py --model_path models/windfm

    # Fine-tuned model, specific datasets, single horizon
    python3 scripts/evaluate.py \
        --model_path outputs/windfm-finetuned/best_model.pt \
        --datasets sdwpf kelmarsh \
        --pred_horizons 24
"""

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Resolve project root and make WindFM importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDFM_DIR = PROJECT_ROOT / "WindFM"
if str(WINDFM_DIR) not in sys.path:
    sys.path.insert(0, str(WINDFM_DIR))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model.windfm import WindFM, WindFMTokenizer, WindFMPredictor, calc_time_stamps  # noqa: E402
from models.windfm_wrapper import select_device  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    block_bootstrap,
    compute_all_metrics,
    coverage,
    crps,
    mae,
    pi_width,
    r_squared,
    rmse,
    skill_score,
)
from evaluation.baselines import (  # noqa: E402
    blend_forecast,
    climatology_crps,
    climatology_forecast,
    persistence_forecast,
    reference_statistics,
)

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
# rated_mw: turbine rated power, used to express errors as % of capacity.
# reference_path: data from a period that ends before every evaluated forecast
#   origin; climatology and blend baselines are fitted on it. None = no
#   reference, so only persistence is scored.
DATASET_REGISTRY = {
    "sdwpf": {
        "path": PROJECT_ROOT / "data" / "sdwpf" / "processed" / "test.parquet",
        "name": "SDWPF",
        "rated_mw": 1.5,
        # Chronological split: train ends before 2021-09-01, test starts 2021-11-01
        "reference_path": PROJECT_ROOT / "data" / "sdwpf" / "processed" / "train.parquet",
    },
    "kelmarsh": {
        "path": PROJECT_ROOT / "data" / "kelmarsh" / "processed" / "eval.parquet",
        "name": "Kelmarsh",
        "rated_mw": 2.05,
        "reference_path": None,
    },
    "penmanshiel": {
        "path": PROJECT_ROOT / "data" / "penmanshiel" / "processed" / "eval.parquet",
        "name": "Penmanshiel",
        "rated_mw": 2.05,
        "reference_path": None,
    },
    "hill_of_towie": {
        "path": PROJECT_ROOT / "data" / "hill_of_towie" / "processed" / "eval.parquet",
        "name": "Hill of Towie",
        "rated_mw": 2.3,
        # Year before the evaluation year, built with
        # python -m src.data.hot_loader --zips <2019.zip> --out reference.parquet
        "reference_path": PROJECT_ROOT / "data" / "hill_of_towie" / "processed" / "reference.parquet",
    },
}

# Aliases for convenience (e.g. "sdwpf_test" -> "sdwpf")
DATASET_ALIASES = {
    "sdwpf_test": "sdwpf",
}

BOOTSTRAP_BLOCK_HOURS = 336  # windows whose origins fall in the same 14 days are resampled together
N_BOOTSTRAP = 2000


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_path: str,
    tokenizer_path: str,
    device: str,
) -> tuple:
    """Load WindFM model and tokenizer, supporting both HF-format dirs and
    single-file .pt/.pth checkpoints (for fine-tuned models)."""

    model_path = Path(model_path)
    tokenizer_path = Path(tokenizer_path)

    # --- Tokenizer: always loaded from a HF-format directory ---
    print(f"  Loading tokenizer from {tokenizer_path}")
    tokenizer = WindFMTokenizer.from_pretrained(str(tokenizer_path))

    # --- Model ---
    if model_path.is_dir():
        # HF-format directory (zero-shot weights)
        print(f"  Loading model from directory {model_path}")
        model = WindFM.from_pretrained(str(model_path))
    elif model_path.is_file() and model_path.suffix in (".pt", ".pth"):
        # Single-file checkpoint (fine-tuned)
        print(f"  Loading fine-tuned checkpoint from {model_path}")
        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=False)

        # The checkpoint may contain the full state dict directly, or wrap it
        # inside a dict with a "model_state_dict" (or similar) key.
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # We need the architecture config.  First try loading the base model
        # from the default HF directory so we get the correct architecture,
        # then swap in the fine-tuned weights.
        base_model_dir = PROJECT_ROOT / "models" / "windfm"
        print(f"  Initializing architecture from {base_model_dir}")
        model = WindFM.from_pretrained(str(base_model_dir))
        model.load_state_dict(state_dict, strict=False)
    else:
        raise FileNotFoundError(
            f"Model path {model_path} is neither a directory nor a .pt/.pth file."
        )

    tokenizer.to(device).eval()
    model.to(device).eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------

def select_windows(
    turbine_df: pd.DataFrame,
    t0: pd.Timestamp,
    lookback: int,
    horizon: int,
    stride: int,
    offset: int,
) -> tuple[list[int], int]:
    """Pick evaluation windows for one turbine on a fixed grid of origins.

    Forecast origins lie at t0 + lookback + offset + j * stride hours. A
    window is kept only if every one of its lookback + horizon hours is
    present in *turbine_df* (sorted by time, one row per hour), so the
    context ends exactly one hour before the first forecast hour.

    Returns (row positions of the first context hour of each kept window,
    number of grid origins tried).
    """
    hours = np.rint(
        (turbine_df["time"] - t0) / pd.Timedelta(hours=1)
    ).to_numpy().astype(np.int64)
    length = lookback + horizon
    positions = []
    n_grid = 0
    origin = lookback + offset
    while origin + horizon - 1 <= hours[-1]:
        n_grid += 1
        start = origin - lookback
        pos = int(np.searchsorted(hours, start))
        # hours are unique and sorted, so matching both ends means no gaps
        if (
            pos + length <= len(hours)
            and hours[pos] == start
            and hours[pos + length - 1] == start + length - 1
        ):
            positions.append(pos)
        origin += stride
    return positions, n_grid


def turbine_windows(
    df: pd.DataFrame,
    turbine_ids: list,
    t0: pd.Timestamp,
    lookback: int,
    horizon: int,
    stride: int,
):
    """Yield (turbine id, its rows sorted by time, origin offset in hours,
    window positions, number of grid origins) for each turbine in order.

    The turbines' origin grids are shifted by evenly spaced offsets within one
    stride, so they cover different weather.
    """
    for turb_idx, turb_id in enumerate(turbine_ids):
        turb_df = df[df["TurbID"] == turb_id].sort_values("time").reset_index(drop=True)
        offset = round(turb_idx * stride / len(turbine_ids))
        positions, n_grid = select_windows(turb_df, t0, lookback, horizon, stride, offset)
        yield turb_id, turb_df, offset, positions, n_grid


def baseline_points(context_power: np.ndarray, ref: dict | None, horizon: int) -> dict:
    """Naive point forecasts for hours 1..horizon after the context: persistence,
    plus climatology (mean and median) and blend when the turbine's reference
    statistics *ref* (from reference_statistics) are given."""
    points = {"persistence": persistence_forecast(context_power, horizon)}
    if ref is not None:
        points["climatology"] = climatology_forecast(ref["mean"], horizon)
        points["climatology_median"] = climatology_forecast(ref["median"], horizon)
        points["blend"] = blend_forecast(context_power[-1], ref["mean"], ref["rho"][:horizon])
    return points


# ---------------------------------------------------------------------------
# Single-window prediction
# ---------------------------------------------------------------------------

def predict_window(
    predictor: WindFMPredictor,
    ctx_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    pred_horizon: int,
    n_samples: int,
    temperature: float,
    top_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run WindFM on a single (context, ground_truth) window.

    Returns
    -------
    y_true : ndarray of shape (pred_horizon,)
    y_samples : ndarray of shape (pred_horizon, n_samples)
    """

    x_timestamp = pd.to_datetime(ctx_df["time"]).reset_index(drop=True)
    y_timestamp = pd.to_datetime(gt_df["time"]).reset_index(drop=True)

    # Ensure tz-naive (WindFM's calc_time_stamps uses .dt.minute etc.)
    if x_timestamp.dt.tz is not None:
        x_timestamp = x_timestamp.dt.tz_localize(None)
    if y_timestamp.dt.tz is not None:
        y_timestamp = y_timestamp.dt.tz_localize(None)

    feature_cols = predictor.feature_cols
    input_df = ctx_df[feature_cols].reset_index(drop=True)

    # WindFMPredictor.generate slices the sample axis to pred_len, so one call
    # returns at most pred_horizon samples; larger counts are drawn in chunks.
    chunks = []
    remaining = n_samples
    while remaining > 0:
        count = min(remaining, pred_horizon)
        pred_df = predictor.predict(
            df=input_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_horizon,
            T=temperature,
            top_k=0,
            top_p=top_p,
            sample_count=count,
            verbose=False,
        )
        chunks.append(pred_df.values)
        remaining -= count

    y_true = gt_df["power"].values.astype(np.float64)
    y_samples = np.concatenate(chunks, axis=1).astype(np.float64)  # (pred_horizon, n_samples)

    return y_true, y_samples


# ---------------------------------------------------------------------------
# Skill against a baseline
# ---------------------------------------------------------------------------

def summarize_skill(
    model_sums: np.ndarray,
    ref_sums: np.ndarray,
    blocks: np.ndarray,
    turbines: np.ndarray,
    root: bool,
    seed: int,
) -> dict:
    """Skill of WindFM against one baseline from per-window error sums.

    root=False for sums of absolute errors (MAE skill) or CRPS, root=True for
    sums of squared errors (RMSE skill). The verdict is "beats" / "loses"
    when the 95% block-bootstrap interval lies entirely above / below zero,
    otherwise "tie".
    """
    f = np.sqrt if root else (lambda x: x)

    def stat(s):
        return skill_score(f(s[0]), f(s[1]))

    boot = block_bootstrap(
        np.column_stack([model_sums, ref_sums]), blocks, stat, N_BOOTSTRAP, seed
    )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_turbine = np.array([
        stat([model_sums[turbines == t].sum(), ref_sums[turbines == t].sum()])
        for t in np.unique(turbines)
    ])
    return {
        "skill": stat([model_sums.sum(), ref_sums.sum()]),
        "ci95": [float(lo), float(hi)],
        "verdict": "beats" if lo > 0 else ("loses" if hi < 0 else "tie"),
        "per_turbine": {
            "min": float(per_turbine.min()),
            "median": float(np.median(per_turbine)),
            "max": float(per_turbine.max()),
            "n_positive": int((per_turbine > 0).sum()),
            "n_turbines": int(len(per_turbine)),
        },
    }


# ---------------------------------------------------------------------------
# Per-dataset evaluation
# ---------------------------------------------------------------------------

def evaluate_dataset(
    dataset_key: str,
    predictor: WindFMPredictor,
    pred_horizons: list[int],
    n_samples: int,
    n_turbines: int,
    lookback: int,
    temperature: float,
    top_p: float,
    origin_stride: int,
    seed: int,
) -> tuple[dict, list[dict], dict]:
    """Evaluate WindFM and the baselines on the same windows of one dataset.

    Returns (results by horizon, one record per window, protocol details).
    """

    info = DATASET_REGISTRY[dataset_key]
    parquet_path = info["path"]
    dataset_name = info["name"]
    rated_mw = info["rated_mw"]
    max_h = max(pred_horizons)

    print(f"\n{'='*60}")
    print(f"  Dataset: {dataset_name}  ({parquet_path.name})")
    print(f"{'='*60}")

    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"])
    t0 = df["time"].min()

    turbine_ids = sorted(df["TurbID"].unique())
    if n_turbines > 0:
        # Evenly subsample turbines
        indices = np.linspace(0, len(turbine_ids) - 1, min(n_turbines, len(turbine_ids)), dtype=int)
        turbine_ids = [turbine_ids[i] for i in indices]

    # Climatology and blend are fitted on the reference period only
    ref_stats, ref_period = None, None
    if info["reference_path"] is None:
        print("  No reference period: climatology and blend baselines skipped")
    else:
        ref_df = pd.read_parquet(info["reference_path"])
        ref_df["time"] = pd.to_datetime(ref_df["time"])
        ref_stats = reference_statistics(ref_df, max_h)
        ref_period = (ref_df["time"].min(), ref_df["time"].max())
        print(f"  Reference period: {ref_period[0]} .. {ref_period[1]}")

    print(f"  Evaluating {len(turbine_ids)} turbine(s), origins every {origin_stride}h")

    records, y_true_all, samples_all, clim_bands = [], [], [], []
    points_all: dict[str, list[np.ndarray]] = {}
    offsets, n_grid_total = {}, 0

    windows = turbine_windows(df, turbine_ids, t0, lookback, max_h, origin_stride)
    for turb_idx, (turb_id, turb_df, offset, positions, n_grid) in enumerate(windows):
        offsets[turb_id] = offset
        n_grid_total += n_grid

        print(
            f"    Turbine {turb_id} [{turb_idx+1}/{len(turbine_ids)}]: "
            f"{len(positions)}/{n_grid} window(s) ...",
            end="",
            flush=True,
        )

        for pos in positions:
            ctx_df = turb_df.iloc[pos : pos + lookback]
            gt_df = turb_df.iloc[pos + lookback : pos + lookback + max_h]
            origin = gt_df["time"].iloc[0]
            if ref_period is not None and origin <= ref_period[1]:
                raise ValueError(
                    f"Reference data reaches {ref_period[1]}, not before forecast origin {origin}"
                )

            y_true, y_samples = predict_window(
                predictor, ctx_df, gt_df, max_h, n_samples, temperature, top_p,
            )

            context_power = ctx_df["power"].to_numpy(dtype=np.float64)
            ref = None if ref_stats is None else ref_stats[turb_id]
            points = {
                "windfm": np.median(y_samples, axis=1),
                **baseline_points(context_power, ref, max_h),
            }
            if ref is not None:
                # Probabilistic climatology: the reference-period distribution
                crps_clim = climatology_crps(ref["values"], y_true)
                clim_bands.append(np.percentile(ref["values"], [5, 95]))

            record = {
                "turbine": turb_id,
                "origin": origin.isoformat(),
                "block": int((origin - t0) // pd.Timedelta(hours=BOOTSTRAP_BLOCK_HOURS)),
            }
            for h in pred_horizons:
                err = {m: y_true[:h] - p[:h] for m, p in points.items()}
                record[str(h)] = {
                    "abs_err_sum": {m: float(np.abs(e).sum()) for m, e in err.items()},
                    "sq_err_sum": {m: float((e ** 2).sum()) for m, e in err.items()},
                    "crps_sum": {"windfm": crps(y_true[:h], y_samples[:h]) * h},
                }
                if ref_stats is not None:
                    record[str(h)]["crps_sum"]["climatology"] = float(crps_clim[:h].sum())
            records.append(record)
            y_true_all.append(y_true)
            samples_all.append(y_samples)
            for m, p in points.items():
                points_all.setdefault(m, []).append(p)

        print(" done")

    if not records:
        print(f"  No valid windows for {dataset_name} -- skipping")
        return {str(h): {"error": "no valid windows"} for h in pred_horizons}, [], {}

    baselines = [m for m in points_all if m != "windfm"]
    blocks = np.array([r["block"] for r in records])
    turbines = np.array([r["turbine"] for r in records])

    results_by_horizon = {}
    for h in pred_horizons:
        yt = np.concatenate([y[:h] for y in y_true_all])
        ys = np.concatenate([s[:h] for s in samples_all])

        # WindFM: point forecast = median of samples (as in compute_all_metrics)
        metrics = compute_all_metrics(yt, ys)
        metrics["rmse_sample_mean"] = rmse(yt, ys.mean(axis=1))
        metrics["mae_pct_rated"] = 100.0 * metrics["mae"] / rated_mw
        metrics["rmse_pct_rated"] = 100.0 * metrics["rmse"] / rated_mw
        metrics["n_windows"] = len(records)
        metrics["n_timesteps"] = int(yt.shape[0])
        metrics["n_turbines"] = int(len(np.unique(turbines)))
        metrics["n_samples"] = int(ys.shape[1])

        metrics["baselines"] = {}
        for m in baselines:
            yp = np.concatenate([p[:h] for p in points_all[m]])
            metrics["baselines"][m] = {
                "mae": mae(yt, yp),
                "rmse": rmse(yt, yp),
                "r_squared": r_squared(yt, yp),
                "mae_pct_rated": 100.0 * mae(yt, yp) / rated_mw,
                "rmse_pct_rated": 100.0 * rmse(yt, yp) / rated_mw,
            }

        def sums(kind: str, method: str) -> np.ndarray:
            return np.array([r[str(h)][kind][method] for r in records])

        metrics["skill"] = {
            m: {
                "mae": summarize_skill(
                    sums("abs_err_sum", "windfm"), sums("abs_err_sum", m),
                    blocks, turbines, root=False, seed=seed,
                ),
                "rmse": summarize_skill(
                    sums("sq_err_sum", "windfm"), sums("sq_err_sum", m),
                    blocks, turbines, root=True, seed=seed,
                ),
            }
            for m in baselines
        }

        if ref_stats is not None:
            lo = np.concatenate([np.full(h, b[0]) for b in clim_bands])
            hi = np.concatenate([np.full(h, b[1]) for b in clim_bands])
            metrics["baselines"]["climatology"].update({
                "crps": float(sums("crps_sum", "climatology").sum() / yt.shape[0]),
                "coverage_90": coverage(yt, lo, hi),
                "pi_width_90": pi_width(lo, hi),
            })
            metrics["skill"]["climatology"]["crps"] = summarize_skill(
                sums("crps_sum", "windfm"), sums("crps_sum", "climatology"),
                blocks, turbines, root=False, seed=seed,
            )
        results_by_horizon[str(h)] = metrics

        print(f"  Results ({h}h): MAE={metrics['mae']:.4f}  "
              f"RMSE={metrics['rmse']:.4f}  R²={metrics['r_squared']:.4f}  "
              f"CRPS={metrics['crps']:.4f}  Cov90={metrics['coverage_90']:.2%}")

    protocol = {
        "t0": t0.isoformat(),
        "rated_mw": rated_mw,
        "origin_stride_hours": origin_stride,
        "turbine_offsets_hours": offsets,
        "n_grid_origins": n_grid_total,
        "n_windows": len(records),
        "windfm_point_forecast": "median of samples",
        "bootstrap": {
            "block_hours": BOOTSTRAP_BLOCK_HOURS,
            "n_blocks": int(len(np.unique(blocks))),
            "n_boot": N_BOOTSTRAP,
            "interval": "2.5-97.5 percentile",
        },
        "reference": None if ref_stats is None else {
            "path": str(info["reference_path"].relative_to(PROJECT_ROOT)),
            "period": [ref_period[0].isoformat(), ref_period[1].isoformat()],
            "climatology_mean_mw": {t: ref_stats[t]["mean"] for t in turbine_ids},
            "climatology_median_mw": {t: ref_stats[t]["median"] for t in turbine_ids},
            "rho_mean_over_turbines": {
                str(k): float(np.mean([ref_stats[t]["rho"][k - 1] for t in turbine_ids]))
                for k in sorted({1, *pred_horizons})
            },
        },
    }
    return results_by_horizon, records, protocol


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: dict) -> None:
    """Print a formatted summary table of results across datasets and horizons."""

    print(f"\n{'='*100}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*100}")

    header = f"{'Dataset':<18} {'Horizon':>8} {'MAE':>10} {'RMSE':>10} {'R²':>8} {'CRPS':>10} {'AQL':>10} {'Cov90':>8} {'Cov50':>8} {'Windows':>8}"
    print(header)
    print("-" * 100)

    for dataset_key, horizons in all_results.items():
        dataset_name = DATASET_REGISTRY.get(dataset_key, {}).get("name", dataset_key)
        for horizon, metrics in horizons.items():
            if "error" in metrics:
                print(f"{dataset_name:<18} {horizon:>7}h {'ERROR':>10}")
                continue
            print(
                f"{dataset_name:<18} {horizon:>7}h "
                f"{metrics['mae']:>10.4f} "
                f"{metrics['rmse']:>10.4f} "
                f"{metrics['r_squared']:>8.4f} "
                f"{metrics['crps']:>10.4f} "
                f"{metrics['aql']:>10.4f} "
                f"{metrics['coverage_90']:>7.2%} "
                f"{metrics['coverage_50']:>7.2%} "
                f"{metrics['n_windows']:>8d}"
            )

    print(f"\n  MAE (MW) per method; WindFM MAE skill vs baseline [95% CI] verdict")
    print("-" * 100)
    for dataset_key, horizons in all_results.items():
        dataset_name = DATASET_REGISTRY.get(dataset_key, {}).get("name", dataset_key)
        for horizon, metrics in horizons.items():
            if "error" in metrics:
                continue
            line = f"{dataset_name:<18} {horizon:>7}h  WindFM {metrics['mae']:.4f}"
            for m, b in metrics["baselines"].items():
                s = metrics["skill"][m]["mae"]
                line += (f" | {m} {b['mae']:.4f} skill {s['skill']:+.3f} "
                         f"[{s['ci95'][0]:+.3f},{s['ci95'][1]:+.3f}] {s['verdict']}")
            print(line)

    print(f"{'='*100}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate WindFM models on wind-power forecasting datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/windfm",
        help="Path to model weights (directory for zero-shot, .pt file for fine-tuned).",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="models/windfm-tokenizer",
        help="Path to tokenizer weights directory.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(DATASET_REGISTRY.keys()),
        help="Comma-separated list of datasets to evaluate. "
             "Available: " + ", ".join(DATASET_REGISTRY.keys()),
    )
    parser.add_argument(
        "--pred_horizons",
        type=str,
        default="24,48,72,168",
        help="Comma-separated prediction horizons in hours.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=100,
        help="Number of probabilistic forecast samples.",
    )
    parser.add_argument(
        "--n_turbines",
        type=int,
        default=0,
        help="Number of turbines to evaluate per dataset (0 = all).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=240,
        help="Lookback / context window in hours.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cpu", "cuda"],
        help="Compute device; auto picks MPS, then CUDA, then CPU.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/evaluation/latest",
        help="Directory for saving result files (the default keeps runs away from "
             "the committed results in outputs/evaluation/).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for autoregressive generation.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Nucleus sampling (top-p) threshold.",
    )
    parser.add_argument(
        "--origin_stride",
        type=int,
        default=720,
        help="Hours between forecast origins of one turbine (staggered across turbines).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for WindFM sampling and the bootstrap.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _relative_to_root(path: Path) -> str:
    """Path as stored in the results file: relative to the project root when
    inside it, so saved results carry no machine-specific directories."""
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def main():
    args = parse_args()
    args.device = select_device(args.device)

    # Resolve relative paths w.r.t. project root
    model_path = (
        Path(args.model_path)
        if Path(args.model_path).is_absolute()
        else PROJECT_ROOT / args.model_path
    )
    tokenizer_path = (
        Path(args.tokenizer_path)
        if Path(args.tokenizer_path).is_absolute()
        else PROJECT_ROOT / args.tokenizer_path
    )
    output_dir = (
        Path(args.output_dir)
        if Path(args.output_dir).is_absolute()
        else PROJECT_ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_horizons = [int(h.strip()) for h in args.pred_horizons.split(",")]

    # Parse comma-separated datasets and resolve aliases
    raw_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    datasets = []
    for d in raw_datasets:
        resolved = DATASET_ALIASES.get(d, d)
        if resolved not in DATASET_REGISTRY:
            print(f"WARNING: unknown dataset '{d}' -- skipping")
            continue
        datasets.append(resolved)

    print("WindSight Evaluation Runner")
    print(f"  Model       : {model_path}")
    print(f"  Tokenizer   : {tokenizer_path}")
    print(f"  Datasets    : {datasets}")
    print(f"  Horizons    : {pred_horizons}h")
    print(f"  Samples     : {args.n_samples}")
    print(f"  Lookback    : {args.lookback}h")
    print(f"  Device      : {args.device}")
    print(f"  Temperature : {args.temperature}")
    print(f"  Top-p       : {args.top_p}")
    print(f"  Origin step : {args.origin_stride}h")
    print(f"  Seed        : {args.seed}")
    print(f"  Output dir  : {output_dir}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    print("\nLoading model and tokenizer ...")
    model, tokenizer = load_model_and_tokenizer(
        model_path=str(model_path),
        tokenizer_path=str(tokenizer_path),
        device=args.device,
    )

    predictor = WindFMPredictor(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        max_context=512,
        clip=5,
    )
    print("  Model loaded successfully.\n")

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------
    all_results, all_windows, all_protocols = {}, {}, {}
    wall_start = time.time()

    for ds_key in datasets:
        ds_results, ds_windows, ds_protocol = evaluate_dataset(
            dataset_key=ds_key,
            predictor=predictor,
            pred_horizons=pred_horizons,
            n_samples=args.n_samples,
            n_turbines=args.n_turbines,
            lookback=args.lookback,
            temperature=args.temperature,
            top_p=args.top_p,
            origin_stride=args.origin_stride,
            seed=args.seed,
        )
        all_results[ds_key] = ds_results
        all_windows[ds_key] = ds_windows
        all_protocols[ds_key] = ds_protocol

    wall_elapsed = time.time() - wall_start

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    # Derive a short model name for the output filename
    model_name = model_path.stem if model_path.is_file() else model_path.name
    results_file = output_dir / f"results_{model_name}.json"

    output_payload = {
        "command": shlex.join(["python", "scripts/evaluate.py", *sys.argv[1:]]),
        "model_path": _relative_to_root(model_path),
        "tokenizer_path": _relative_to_root(tokenizer_path),
        "pred_horizons": pred_horizons,
        "n_samples": args.n_samples,
        "lookback": args.lookback,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "device": args.device,
        "origin_stride": args.origin_stride,
        "seed": args.seed,
        "wall_time_seconds": round(wall_elapsed, 2),
        "results": all_results,
        "protocol": all_protocols,
        "windows": all_windows,
    }

    with open(results_file, "w") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nResults saved to {results_file}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print_summary_table(all_results)
    print(f"Total wall time: {wall_elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
