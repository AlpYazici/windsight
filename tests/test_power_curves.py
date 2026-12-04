"""Physical checks on every turbine's power curve, and checks that each curve
really comes from the source its ``power_curve_type`` claims."""

import csv
import json
from pathlib import Path

import numpy as np

from src.data.turbine_db import (
    OEDB_CURVES_PATH,
    TURBINE_SPECS_PATH,
    estimate_power_array,
    get_turbine,
    list_turbines,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIT_RESULT = REPO_ROOT / "outputs" / "evaluation" / "power_curve_hot" / "fit_swt23vs82.json"
STEP = 0.01  # m/s


def _turbines():
    return [get_turbine(n) for n in list_turbines()]


def _raw_entries() -> dict:
    raw = json.loads(TURBINE_SPECS_PATH.read_text())
    return {f"{e['manufacturer']} {e['model']}": e for e in raw["turbines"]}


def _power(ts, speeds):
    return estimate_power_array(ts.full_name, np.asarray(speeds, dtype=float))


class TestCurvePhysics:
    def test_zero_below_cut_in(self):
        for ts in _turbines():
            speeds = np.arange(0.0, ts.cut_in_speed_ms, STEP)
            assert np.all(_power(ts, speeds) == 0.0), ts.full_name

    def test_zero_above_cut_out(self):
        for ts in _turbines():
            speeds = ts.cut_out_speed_ms + np.array([1e-6, STEP, 0.25, 0.5, 1.0, 5.0, 20.0])
            assert np.all(_power(ts, speeds) == 0.0), ts.full_name

    def test_positive_between_cut_in_and_cut_out(self):
        for ts in _turbines():
            speeds = np.arange(ts.cut_in_speed_ms + STEP, ts.cut_out_speed_ms, STEP)
            assert np.all(_power(ts, speeds) > 0.0), ts.full_name

    def test_monotonic_up_to_rated_speed(self):
        for ts in _turbines():
            speeds = np.arange(ts.cut_in_speed_ms, ts.rated_speed_ms + STEP / 2, STEP)
            assert np.all(np.diff(_power(ts, speeds)) >= 0.0), ts.full_name

    def test_rated_power_reached_at_rated_speed(self):
        for ts in _turbines():
            assert _power(ts, [ts.rated_speed_ms])[0] >= 0.99 * ts.rated_power_kw, ts.full_name

    def test_never_far_above_rated(self):
        # Published curves may exceed rated slightly (GE 2.5-120: 2530 kW);
        # anything more would point to a unit error.
        for ts in _turbines():
            speeds = np.arange(0.0, ts.cut_out_speed_ms + 1.0, STEP)
            assert _power(ts, speeds).max() <= 1.02 * ts.rated_power_kw, ts.full_name

    def test_speed_fields_ordered(self):
        for ts in _turbines():
            assert 0 < ts.cut_in_speed_ms < ts.rated_speed_ms < ts.cut_out_speed_ms, ts.full_name


class TestCurveProvenance:
    def test_every_turbine_is_labelled(self):
        for ts in _turbines():
            assert ts.power_curve_type in {"published", "empirical", "generic"}, ts.full_name
            assert ts.power_curve_source, ts.full_name

    def test_published_curves_are_the_vendored_oedb_rows(self):
        with open(OEDB_CURVES_PATH, newline="") as fh:
            rows = list(csv.reader(fh))
        speeds = [float(v) for v in rows[0][1:]]
        table = {r[0]: [(s, float(p) / 1000.0) for s, p in zip(speeds, r[1:]) if p != ""]
                 for r in rows[1:]}
        published = 0
        for name, entry in _raw_entries().items():
            if entry["power_curve_type"] != "published":
                assert "oedb_turbine_type" not in entry, name
                continue
            published += 1
            assert "power_curve" not in entry, name
            ts = get_turbine(name)
            got = [(p.wind_speed, p.power_kw) for p in ts.power_curve]
            assert got == table[entry["oedb_turbine_type"]], name
        assert published == len(table)

    def test_empirical_curve_is_the_fit_output(self):
        fit = json.loads(FIT_RESULT.read_text())["fit"]["app_curve"]
        empirical = [n for n, e in _raw_entries().items() if e["power_curve_type"] == "empirical"]
        assert empirical == ["Siemens SWT-2.3-VS-82"]
        ts = get_turbine(empirical[0])
        assert [(p.wind_speed, p.power_kw) for p in ts.power_curve] == [
            (p["wind_speed"], p["power_kw"]) for p in fit
        ]

    def test_generic_curves_follow_the_labelled_formula(self):
        for ts in _turbines():
            if ts.power_curve_type != "generic":
                continue
            for pt in ts.power_curve:
                v, ci, vr = pt.wind_speed, ts.cut_in_speed_ms, ts.rated_speed_ms
                if v < ci or v > ts.cut_out_speed_ms:
                    expected = 0.0
                elif v >= vr:
                    expected = ts.rated_power_kw
                else:
                    expected = ts.rated_power_kw * ((v - ci) / (vr - ci)) ** 3
                assert abs(pt.power_kw - expected) < 0.01, (ts.full_name, v)

    def test_speed_fields_follow_stated_rule_for_measured_curves(self):
        # turbine_specs.json "speed_fields": cut-in = lowest curve speed with
        # non-zero power, rated speed = lowest curve speed with >= 99% of rated.
        for ts in _turbines():
            if ts.power_curve_type == "generic":
                continue
            pts = [(p.wind_speed, p.power_kw) for p in ts.power_curve]
            assert ts.cut_in_speed_ms == next(v for v, p in pts if p > 0), ts.full_name
            assert ts.rated_speed_ms == next(
                v for v, p in pts if p >= 0.99 * ts.rated_power_kw), ts.full_name
