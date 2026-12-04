#!/usr/bin/env python3
"""
How much do the Hill of Towie skill results depend on WindFM's sampling seed
and on the bootstrap block length?

The 95% intervals of evaluate.py and evaluate_app.py resample forecast windows
only; WindFM's own Monte-Carlo noise is not in them, because each run uses one
sampling seed. This script reads the per-window error sums that those runs
store (no model is run) for several seeds and

  - recomputes every skill for each seed (the 14-day interval of each file is
    checked against the value stored in it);
  - pools the seeds by averaging each window's error sums over the seeds and
    recomputes the skill with 95% block-bootstrap intervals for 14-, 28- and
    42-day blocks of forecast origins.

Skill = 1 - error(model) / error(reference). Pass the files in seed order; the
i-th --measured file is paired with the i-th --app file.

Usage (from the repository root):
    python scripts/skill_robustness.py \\
        --measured outputs/evaluation/baselines_hot2020/results_windfm.json \\
                   outputs/evaluation/seed_check/measured_seed1/results_windfm.json \\
                   outputs/evaluation/seed_check/measured_seed2/results_windfm.json \\
        --app outputs/evaluation/app_pipeline_hot2020/results_app_pipeline.json \\
              outputs/evaluation/seed_check/app_seed1/results_app_pipeline.json \\
              outputs/evaluation/seed_check/app_seed2/results_app_pipeline.json \\
        --output outputs/evaluation/seed_check/skill_robustness.json
"""

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate as ev  # noqa: E402

DATASET = "hill_of_towie"
BASELINES = ["persistence", "climatology", "climatology_median", "blend"]
BLOCK_DAYS = [14, 28, 42]

# (label, model source, model key, reference source, reference key, kinds)
# source "measured": evaluate.py file (WindFM on measured history);
# source "app": evaluate_app.py file (the app's weather-driven pipeline).
POINT = (("mae", "abs_err_sum", False), ("rmse", "sq_err_sum", True))
CRPS = (("crps", "crps_sum", False),)
COMPARISONS = (
    [(f"windfm_measured vs {b}", "measured", "windfm", "measured", b, POINT) for b in BASELINES]
    + [("windfm_measured vs climatological distribution", "measured", "windfm", "measured", "climatology", CRPS)]
    + [(f"app_clip vs {b}", "app", "windfm_app_clip", "app", b, POINT) for b in BASELINES]
    + [("app_clip vs climatological distribution", "app", "windfm_app_clip", "app", "climatology", CRPS)]
    + [("windfm_weather vs windfm_measured", "app", "windfm_weather", "measured", "windfm", POINT + CRPS)]
)


def load(path: str, source: str) -> dict:
    d = json.loads((PROJECT_ROOT / path).read_text())
    if source == "measured":
        windows, protocol = d["windows"][DATASET], d["protocol"][DATASET]
        seed = d["seed"]
    else:
        windows, protocol = d["windows"], d["protocol"]
        seed = d["settings"]["seed"]
    key = {(w["turbine"], w["origin"]): w for w in windows}
    return {"path": path, "data": d, "seed": seed, "by_window": key, "t0": protocol["t0"]}


def stored_skill(run: dict, source: str, label_model: str, ref: str, h: str, metric: str):
    res = run["data"]["results"]
    if source == "measured":
        return res[DATASET][h]["skill"].get(ref, {}).get(metric)
    return res[h]["skill"].get(label_model, {}).get(ref, {}).get(metric)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--measured", nargs="+", required=True)
    p.add_argument("--app", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if len(args.measured) != len(args.app):
        raise ValueError("Pass one --measured and one --app file per seed")

    runs = {"measured": [load(f, "measured") for f in args.measured],
            "app": [load(f, "app") for f in args.app]}
    windows = sorted(runs["measured"][0]["by_window"])
    for src, lst in runs.items():
        for r in lst:
            if sorted(r["by_window"]) != windows:
                raise ValueError(f"{r['path']} was computed on different windows")
    seeds = [r["seed"] for r in runs["measured"]]
    if seeds != [r["seed"] for r in runs["app"]] or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one measured and one app file per distinct seed, in the same order")

    t0 = pd.Timestamp(runs["measured"][0]["t0"])
    origins = pd.to_datetime([o for _, o in windows])
    turbines = np.array([t for t, _ in windows])
    hours_since_t0 = (origins - t0) / pd.Timedelta(hours=1)
    blocks = {d: (hours_since_t0 // (24 * d)).to_numpy().astype(int) for d in BLOCK_DAYS}
    stored_blocks = np.array([runs["measured"][0]["by_window"][w]["block"] for w in windows])
    if not np.array_equal(stored_blocks, blocks[ev.BOOTSTRAP_BLOCK_HOURS // 24]):
        raise ValueError("Recomputed 14-day blocks differ from the stored ones")

    horizons = [str(h) for h in runs["measured"][0]["data"]["pred_horizons"]]

    def sums(run, key, kind, h):
        return np.array([run["by_window"][w][h][kind][key] for w in windows])

    out = {}
    max_check_diff = 0.0
    for label, msrc, mkey, rsrc, rkey, kinds in COMPARISONS:
        out[label] = {}
        for h in horizons:
            out[label][h] = {}
            for metric, kind, root in kinds:
                per_seed = []
                m_all, r_all = [], []
                for i, seed in enumerate(seeds):
                    m = sums(runs[msrc][i], mkey, kind, h)
                    r = sums(runs[rsrc][i], rkey, kind, h)
                    m_all.append(m)
                    r_all.append(r)
                    s = ev.summarize_skill(m, r, blocks[14], turbines, root=root, seed=seed)
                    entry = {"seed": seed, "skill": s["skill"], "ci95_14d": s["ci95"], "verdict_14d": s["verdict"]}
                    if msrc == rsrc:  # the file itself stores this comparison
                        stored = stored_skill(runs[msrc][i], msrc, mkey, rkey, h, metric)
                        if stored is not None:
                            diff = max(abs(stored["skill"] - s["skill"]),
                                       *(abs(a - b) for a, b in zip(stored["ci95"], s["ci95"])))
                            max_check_diff = max(max_check_diff, diff)
                    per_seed.append(entry)
                m_pool, r_pool = np.mean(m_all, axis=0), np.mean(r_all, axis=0)
                pooled = {}
                for d in BLOCK_DAYS:
                    s = ev.summarize_skill(m_pool, r_pool, blocks[d], turbines, root=root, seed=0)
                    pooled[f"{d}d"] = {"ci95": s["ci95"], "verdict": s["verdict"],
                                       "n_blocks": int(len(np.unique(blocks[d])))}
                pooled["skill"] = s["skill"]
                pooled["per_turbine_n_positive_of_21"] = s["per_turbine"]["n_positive"]
                vals = [e["skill"] for e in per_seed]
                out[label][h][metric] = {
                    "per_seed": per_seed,
                    "seed_min": min(vals),
                    "seed_max": max(vals),
                    "seed_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    "pooled_over_seeds": pooled,
                }

    n_ts = {h: len(windows) * int(h) for h in horizons}
    errors = {}
    for src, key, name in (("measured", "windfm", "windfm_measured"), ("app", "windfm_app_clip", "app_clip"),
                           ("app", "windfm_weather", "windfm_weather")):
        errors[name] = {
            h: {"mae_per_seed": [float(sums(r, key, "abs_err_sum", h).sum() / n_ts[h]) for r in runs[src]],
                "rmse_per_seed": [float(np.sqrt(sums(r, key, "sq_err_sum", h).sum() / n_ts[h])) for r in runs[src]]}
            for h in horizons
        }

    payload = {
        "command": shlex.join(["python", "scripts/skill_robustness.py", *sys.argv[1:]]),
        "what": ("Skill = 1 - error(model)/error(reference). per_seed: each sampling seed's run. "
                 "pooled_over_seeds: per-window error sums averaged over the seeds, then the skill with "
                 "95% block-bootstrap intervals (2000 resamples, bootstrap seed 0) for 14-, 28- and 42-day "
                 "blocks of forecast origins. RMSE skill compares root mean squared errors. "
                 "app_clip is the app pipeline with clipping only (no weather of the forecast hours)."),
        "seeds": seeds,
        "files": {"measured": args.measured, "app": args.app},
        "n_windows": len(windows),
        "check_max_abs_diff_vs_stored_14d": max_check_diff,
        "errors_mw": errors,
        "skill": out,
    }
    if max_check_diff > 1e-12:
        raise ValueError(f"Recomputed skill differs from the stored values by {max_check_diff}")
    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {args.output}")

    for label in out:
        for h in horizons:
            for metric, e in out[label][h].items():
                pooled = e["pooled_over_seeds"]
                print(f"{label:<45} {h:>4}h {metric:<5} seeds {e['seed_min']:+.3f}..{e['seed_max']:+.3f}  "
                      f"pooled {pooled['skill']:+.3f} "
                      + "  ".join(f"{d}d [{pooled[f'{d}d']['ci95'][0]:+.3f},{pooled[f'{d}d']['ci95'][1]:+.3f}] "
                                  f"{pooled[f'{d}d']['verdict']}" for d in BLOCK_DAYS))


if __name__ == "__main__":
    main()
