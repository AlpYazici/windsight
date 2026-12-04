#!/usr/bin/env python3
"""Fit an empirical power curve for the Siemens SWT-2.3-VS-82 from Hill of Towie SCADA.

Method of bins in the spirit of IEC 61400-12-1, with these simplifications:
  * wind speed is the nacelle-mounted primary (ultrasonic) anemometer,
    ``wtc_PrWindSp_mean``. It sits behind the rotor and no nacelle transfer
    function is applied, so it is not the free-stream speed the standard asks for;
  * no air-density normalisation (the dataset has no pressure signal);
  * 10-minute records from all 21 turbines are pooled.

A record is kept when the turbine was ready to operate for the whole 10 minutes
(``wtc_ScReToOp_timeon`` = 600 s), no turbine, grid, environment or
communication stop was active (``wtc_Sc{Tur,Grd,Env,Com}Sto_timeon`` = 0) and
the power set-point at the end of the period was the rated 2300 kW
(``wtc_PowerRef_endvalue``), i.e. not curtailed, and the primary anemometer read
at least MIN_WS m/s: it reports 0 during sensor faults while the turbine keeps
producing, and the curve is zero below cut-in anyway. Periods without
production at low wind stay in, as the standard requires.

Bins are 0.5 m/s wide and centred on multiples of 0.5 m/s. Starting from the
lowest bin, bins are used while each holds at least MIN_RECORDS records; the
curve ends before the first sparser bin. The curve point of a bin is (mean wind
speed, mean power) of its records.

The fit year (default 2019) is disjoint from the 2020 evaluation year in
outputs/evaluation. A second zip (--check_zip) is binned the same way to show
how stable the curve is from year to year, and every curve, including an
optional published reference curve used for comparison only, is applied to the
check year's filtered records.

Usage (from the repository root):
    python scripts/fit_power_curve.py \
        --fit_zip data/hill_of_towie/raw/2019/2019.zip \
        --check_zip data/hill_of_towie/raw/2020.zip \
        --out outputs/evaluation/power_curve_hot/fit_swt23vs82.json

The fitted curve is written to the output JSON as ``fit.app_curve``; that list is
what data/turbine_specs.json carries for the Siemens SWT-2.3-VS-82.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RATED_KW = 2300.0
BIN_WIDTH = 0.5
MIN_RECORDS = 30
MIN_WS = 0.75
FULL_PERIOD_S = 600
KEYS = ["TimeStamp", "StationId"]
STOP_FLAGS = [
    "wtc_ScTurSto_timeon", "wtc_ScGrdSto_timeon",
    "wtc_ScEnvSto_timeon", "wtc_ScComSto_timeon",
]
# Curve the app used for this turbine before this script existed:
# P = rated * ((v - 4) / (12 - 4))^3 between 4 and 12 m/s, rated to 25 m/s.
GENERIC = {"cut_in": 4.0, "rated_speed": 12.0, "cut_out": 25.0}


def load_records(zip_path: Path) -> tuple[pd.DataFrame, dict]:
    """Read one year zip, return filtered 10-min records and filter counts."""
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        months = sorted({m.group(1) for n in names
                         if (m := re.search(r"tblSCTurbine_(\d{4}_\d{2})\.csv$", n))})
        for month in months:
            def read(table, cols):
                return pd.read_csv(zf.open(f"{table}_{month}.csv"), usecols=KEYS + cols)
            turb = read("tblSCTurbine", ["wtc_PrWindSp_mean", "wtc_PowerRef_endvalue"])
            grid = read("tblSCTurGrid", ["wtc_ActPower_mean"])
            flag = read("tblSCTurFlag", ["wtc_ScReToOp_timeon"] + STOP_FLAGS)
            frames.append(turb.merge(grid, on=KEYS).merge(flag, on=KEYS))
    df = pd.concat(frames, ignore_index=True)

    counts = {"records": int(len(df))}
    df = df.dropna(subset=["wtc_PrWindSp_mean", "wtc_ActPower_mean"])
    counts["with_wind_and_power"] = int(len(df))
    df = df[df["wtc_ScReToOp_timeon"] >= FULL_PERIOD_S]
    counts["ready_full_period"] = int(len(df))
    df = df[(df[STOP_FLAGS] == 0).all(axis=1)]
    counts["no_stop_active"] = int(len(df))
    df = df[df["wtc_PowerRef_endvalue"] >= RATED_KW]
    counts["not_curtailed"] = int(len(df))
    df = df[df["wtc_PrWindSp_mean"] >= MIN_WS]
    counts["wind_speed_at_least_min_ws"] = int(len(df))
    out = pd.DataFrame({
        "ws": df["wtc_PrWindSp_mean"].to_numpy(float),
        "power_kw": df["wtc_ActPower_mean"].to_numpy(float),
    })
    return out, counts


def bin_curve(rec: pd.DataFrame) -> list[dict]:
    """Method of bins: mean wind speed and mean power per 0.5 m/s bin."""
    idx = np.floor(rec["ws"].to_numpy() / BIN_WIDTH + 0.5).astype(int)
    g = rec.groupby(idx)
    table = pd.DataFrame({
        "bin_centre": g.size().index * BIN_WIDTH,
        "n": g.size().to_numpy(),
        "ws_mean": g["ws"].mean().to_numpy(),
        "power_mean_kw": g["power_kw"].mean().to_numpy(),
        "power_std_kw": g["power_kw"].std().to_numpy(),
    })
    sparse = np.nonzero(table["n"].to_numpy() < MIN_RECORDS)[0]
    table = table.iloc[: sparse[0]] if len(sparse) else table
    return [{k: (int(v) if k == "n" else round(float(v), 3)) for k, v in row.items()}
            for row in table.to_dict("records")]


def app_curve(bins: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Curve as stored for the app: (bin mean speed, bin mean power), negatives set to 0."""
    ws = np.array([b["ws_mean"] for b in bins])
    pw = np.clip([b["power_mean_kw"] for b in bins], 0.0, None)
    return np.round(ws, 2), np.round(pw, 1)


def generic_curve(v: np.ndarray) -> np.ndarray:
    ci, vr, co = GENERIC["cut_in"], GENERIC["rated_speed"], GENERIC["cut_out"]
    p = RATED_KW * ((v - ci) / (vr - ci)) ** 3
    p = np.where(v >= vr, RATED_KW, p)
    return np.where((v < ci) | (v > co), 0.0, p)


def interp_curve(ws: np.ndarray, pw: np.ndarray, cut_out: float):
    """Same rule as src/data/turbine_db.py: zero below the first non-zero point
    (cut-in) and above cut-out, last point held up to cut-out."""
    cut_in = ws[np.nonzero(pw > 0)[0][0]]

    def f(v):
        p = np.interp(v, ws, pw, left=0.0, right=pw[-1])
        return np.where((v < cut_in) | (v > cut_out), 0.0, p)
    return f


def load_reference(path: Path, column: str):
    """Normalised (0-1) curve from the renewables.ninja VWF table, scaled to rated."""
    ref = pd.read_csv(path, encoding="latin-1", usecols=["speed", column])
    v, p = ref["speed"].to_numpy(float), ref[column].to_numpy(float) * RATED_KW
    return lambda x: np.interp(x, v, p, left=0.0, right=0.0)


# Curves are compared on 0-20 m/s: above 20 m/s the empirical bins are sparse.
GRID = np.arange(0.0, 20.0001, 0.01)


def speed_at_fraction(f, frac: float) -> float:
    grid = GRID
    hit = np.nonzero(f(grid) >= frac * RATED_KW)[0]
    return round(float(grid[hit[0]]), 2) if len(hit) else None


def score(f, rec: pd.DataFrame) -> dict:
    pred = f(rec["ws"].to_numpy())
    meas = rec["power_kw"].to_numpy()
    return {
        "mean_power_kw": round(float(pred.mean()), 1),
        "bias_kw": round(float(pred.mean() - meas.mean()), 1),
        "bias_pct_of_measured": round(float(100 * (pred.mean() / meas.mean() - 1)), 2),
        "mae_kw": round(float(np.abs(pred - meas).mean()), 1),
        "speed_at_50pct_rated_ms": speed_at_fraction(f, 0.5),
        "speed_at_95pct_rated_ms": speed_at_fraction(f, 0.95),
    }


def max_gap(f, g) -> dict:
    grid = GRID
    d = f(grid) - g(grid)
    i = int(np.argmax(np.abs(d)))
    return {"first_minus_second_kw": round(float(d[i]), 1), "at_ms": round(float(grid[i]), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit_zip", type=Path, required=True)
    ap.add_argument("--check_zip", type=Path)
    ap.add_argument("--reference_csv", type=Path,
                    help="VWF power-curve table, used for comparison only (not redistributable)")
    ap.add_argument("--reference_column", default="Siemens.SWT.2.3.82")
    ap.add_argument("--cut_out", type=float, default=25.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fit_rec, fit_counts = load_records(args.fit_zip)
    fit_bins = bin_curve(fit_rec)
    ws, pw = app_curve(fit_bins)
    fitted = interp_curve(ws, pw, args.cut_out)

    result = {
        "command": shlex.join(["python", "scripts/fit_power_curve.py", *sys.argv[1:]]),
        "method": {
            "wind_speed": "wtc_PrWindSp_mean (nacelle primary anemometer, no transfer function)",
            "power": "wtc_ActPower_mean",
            "filters": ("wtc_ScReToOp_timeon >= 600 s; wtc_Sc{Tur,Grd,Env,Com}Sto_timeon == 0; "
                        f"wtc_PowerRef_endvalue >= 2300 kW; wtc_PrWindSp_mean >= {MIN_WS} m/s"),
            "bin_width_ms": BIN_WIDTH, "min_records_per_bin": MIN_RECORDS,
            "curve_ends": "before the first bin with fewer than min_records_per_bin records",
            "comparison_range_ms": [0.0, 20.0],
            "density_normalisation": None,
            "app_curve": "bin mean speed and bin mean power; negative bin means set to 0",
            "cut_out_ms": args.cut_out,
        },
        "fit": {"zip": args.fit_zip.name, "filter_counts": fit_counts,
                "measured_mean_power_kw": round(float(fit_rec["power_kw"].mean()), 1),
                "bins": fit_bins,
                "app_curve": [{"wind_speed": float(v), "power_kw": float(p)}
                              for v, p in zip(ws, pw)]},
    }

    curves = {"fitted": fitted, "generic_cubic_previous": generic_curve}
    if args.reference_csv:
        curves["published_vwf"] = load_reference(args.reference_csv, args.reference_column)
        result["published_reference"] = {
            "source": ("renewables-ninja/vwf, power_curves/Wind Turbine Power Curves ~ 5 "
                       "(0.01ms with 0.00 w smoother).csv, commit 5ce182d0"),
            "column": args.reference_column,
            "licence_note": ("The VWF power_curves folder is excluded from its BSD licence and "
                             "remains the property of its copyright holders, so only summary "
                             "statistics are stored here, not the curve."),
        }

    if args.check_zip:
        chk_rec, chk_counts = load_records(args.check_zip)
        chk_bins = bin_curve(chk_rec)
        cws, cpw = app_curve(chk_bins)
        curves["fitted_on_check_year"] = interp_curve(cws, cpw, args.cut_out)
        result["check"] = {
            "zip": args.check_zip.name, "filter_counts": chk_counts,
            "measured_mean_power_kw": round(float(chk_rec["power_kw"].mean()), 1),
            "bins": chk_bins,
            "curves_applied_to_check_records": {k: score(f, chk_rec) for k, f in curves.items()},
        }
    result["curves_applied_to_fit_records"] = {k: score(f, fit_rec) for k, f in curves.items()}
    result["pairwise_max_difference"] = {
        f"{a} vs {b}": max_gap(curves[a], curves[b])
        for i, a in enumerate(curves) for b in list(curves)[i + 1:]
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("curves_applied_to_fit_records",
                                             "pairwise_max_difference")}, indent=1))
    if "check" in result:
        print(json.dumps(result["check"]["curves_applied_to_check_records"], indent=1))


if __name__ == "__main__":
    main()
