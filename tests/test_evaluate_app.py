"""The app-pipeline backtest (scripts/evaluate_app.py) runs the app's own
weather-to-forecast steps for past forecast origins and scores them on the
windows and baselines of scripts/evaluate.py. A tiny synthetic response in the
Open-Meteo archive format (tests/fixtures/open_meteo_archive_tiny.json) stands
in for the cached download, the network is blocked and WindFM is replaced by a
fake, so neither the network nor the weights are used."""

import copy
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluate_app", ROOT / "scripts" / "evaluate_app.py")
EA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EA)

from src.data.turbine_db import get_turbine  # noqa: E402  (ROOT is on sys.path now)
from src.evaluation.metrics import crps  # noqa: E402
from src.pipeline.synthetic_power import generate_synthetic_power  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "open_meteo_archive_tiny.json"
TURBINE = EA.TURBINE
SPEC = get_turbine(TURBINE)
LAT, LON, START, END = 57.5, -3.07, "2020-01-01", "2020-01-10"
LOOKBACK, STRIDE = 24, 20
N_SAMPLES, APP_SAMPLES = 8, 5
HORIZONS = [24, 168]
H = EA.P.FORECAST_HOURS


class FakeWrapper:
    """Stands in for WindFMWrapper: records every call and returns samples
    from -0.5 to 2.8 MW (so some fall outside [0, rated]) that differ by call
    and hour."""

    def __init__(self):
        self.calls = []

    def predict(self, df, x_timestamp, y_timestamp, pred_len, sample_count, **kwargs):
        self.calls.append({"df": df.copy(), "x": list(x_timestamp), "y": list(y_timestamp),
                           "n": sample_count})
        values = (np.linspace(-0.5, 2.8, sample_count)[None, :]
                  + 0.01 * len(self.calls) + 0.001 * np.arange(pred_len)[:, None])
        return pd.DataFrame(values, index=y_timestamp,
                            columns=[f"pred-{i}" for i in range(sample_count)])


def _cached_weather(cache_dir: Path):
    shutil.copy(FIXTURE, cache_dir / f"archive_{LAT}_{LON}_{START}_{END}.json")
    with mock.patch("requests.get", side_effect=AssertionError("network used")):
        return EA.load_archive_weather(LAT, LON, START, END, SPEC.hub_height_m, cache_dir)


def _measured():
    """Measured hourly power of two turbines: 220 h in 2020, December 2019 as reference."""
    rng = np.random.default_rng(0)

    def frame(times):
        return pd.concat([
            pd.DataFrame({"time": times, "TurbID": t, "power": rng.uniform(0, 2.3, len(times))})
            for t in ("T01", "T02")
        ], ignore_index=True)

    return (frame(pd.date_range("2020-01-01", periods=220, freq="h", tz="UTC")),
            frame(pd.date_range("2019-12-01", "2019-12-31 23:00", freq="h", tz="UTC")))


def _run(measured=None):
    df, ref = _measured()
    with tempfile.TemporaryDirectory() as tmp:
        weather_df, _, _ = _cached_weather(Path(tmp))
    fake = FakeWrapper()
    results, records, protocol = EA.evaluate_app(
        df, ref, weather_df, fake, TURBINE, HORIZONS, N_SAMPLES, APP_SAMPLES,
        LOOKBACK, STRIDE, 0, measured,
    )
    return df, weather_df, fake, results, records, protocol


def _measured_payload(records):
    """An evaluate.py-style payload for the same windows."""
    windows = []
    for r in records:
        w = copy.deepcopy(r)
        for h in map(str, HORIZONS):
            for kind in ("abs_err_sum", "sq_err_sum", "crps_sum"):
                w[h][kind]["windfm"] = 0.5 * r[h][kind]["windfm_app"]
        windows.append(w)
    results = {str(h): {k: 0.123 for k in EA.MEASURED_METRICS} for h in HORIZONS}
    return {"windows": {EA.DATASET: windows}, "results": {EA.DATASET: results}}


class TestWeatherCache:
    def test_cached_response_is_used_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            weather_df, raw, path = _cached_weather(Path(tmp))
        expected = EA.weather._hourly_to_windfm(json.loads(FIXTURE.read_text()), SPEC.hub_height_m)
        pd.testing.assert_frame_equal(weather_df, expected)
        assert len(weather_df) == 240 and raw["latitude"] == 57.5

    def test_missing_cache_is_downloaded_once_and_saved(self):
        data = json.loads(FIXTURE.read_text())
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(EA.weather, "_fetch_historical_cached", return_value=data) as fetch:
            first, _, path = EA.load_archive_weather(LAT, LON, START, END, 59.0, Path(tmp))
            second, _, _ = EA.load_archive_weather(LAT, LON, START, END, 59.0, Path(tmp))
            assert path.exists()
        fetch.assert_called_once_with(LAT, LON, START, END, 0)
        pd.testing.assert_frame_equal(first, second)


class TestAppBacktest:
    def test_windows_are_those_of_evaluate(self):
        df, _, _, _, records, protocol = _run()
        t0 = df["time"].min()
        expected = [
            turb_df["time"].iloc[pos + LOOKBACK].isoformat()
            for _, turb_df, _, positions, _ in EA.ev.turbine_windows(
                df, ["T01", "T02"], t0, LOOKBACK, H, STRIDE)
            for pos in positions
        ]
        assert [r["origin"] for r in records] == expected
        assert len(records) == protocol["n_windows"] == 3

    def test_model_sees_only_weather_before_the_origin(self):
        _, weather_df, fake, _, records, _ = _run()
        assert len(fake.calls) == len(records)
        wind = weather_df.set_index("time")["wind_speed"]
        for call, r in zip(fake.calls, records):
            origin = pd.Timestamp(r["origin"])
            hours = pd.date_range(origin - pd.Timedelta(hours=LOOKBACK), periods=LOOKBACK, freq="h")
            assert call["x"] == list(hours)
            assert call["y"] == list(pd.date_range(origin, periods=H, freq="h"))
            assert call["n"] == N_SAMPLES
            ctx = call["df"]
            np.testing.assert_array_equal(ctx["wind_speed"], wind[hours])
            # power is the curve of the archive wind, not the measured power
            np.testing.assert_allclose(ctx["power"], generate_synthetic_power(wind[hours], TURBINE))

    def test_errors_match_hand_computation(self):
        df, weather_df, fake, _, records, _ = _run()
        wind = weather_df.set_index("time")["wind_speed"]
        rated = SPEC.rated_power_kw / 1000.0
        n_calm = 0
        for k, r in enumerate(records):
            origin = pd.Timestamp(r["origin"])
            turb = df[df["TurbID"] == r["turbine"]].set_index("time")["power"]
            hours = pd.date_range(origin, periods=H, freq="h")
            y = turb.reindex(hours).to_numpy()
            fc_wind = wind[hours].to_numpy()
            raw = (np.linspace(-0.5, 2.8, N_SAMPLES)[None, :]
                   + 0.01 * (k + 1) + 0.001 * np.arange(H)[:, None])
            app = np.clip(raw, 0.0, rated)
            calm = (fc_wind < SPEC.cut_in_speed_ms) | (fc_wind > SPEC.cut_out_speed_ms)
            app[calm] = 0.0
            n_calm += calm.sum()
            sample_sets = {
                "windfm_weather": raw,
                "windfm_app": app,
                "windfm_app_clip": np.clip(raw, 0.0, rated),
                f"windfm_app_n{APP_SAMPLES}": app[:, :APP_SAMPLES],
            }
            points = {
                **{m: np.median(s, axis=1) for m, s in sample_sets.items()},
                "archive_wind_curve": generate_synthetic_power(fc_wind, TURBINE),
                "persistence": np.full(H, turb[origin - pd.Timedelta(hours=1)]),
            }
            for h in HORIZONS:
                rec = r[str(h)]
                for m, p in points.items():
                    np.testing.assert_allclose(rec["abs_err_sum"][m], np.abs(y[:h] - p[:h]).sum(), rtol=1e-12)
                for m, s in sample_sets.items():
                    np.testing.assert_allclose(rec["crps_sum"][m], crps(y[:h], s[:h]) * h, rtol=1e-12)
        assert n_calm > 0  # the fixture has calm forecast hours, so zeroing is exercised

    def test_results_have_mae_share_of_rated_and_coverage(self):
        _, _, _, results, _, _ = _run()
        for h in map(str, HORIZONS):
            methods = results[h]["methods"]
            for m in ("windfm_app", "windfm_app_clip", "windfm_weather", f"windfm_app_n{APP_SAMPLES}",
                      "persistence", "climatology", "climatology_median", "blend", "archive_wind_curve"):
                np.testing.assert_allclose(methods[m]["mae_pct_rated"], 100 * methods[m]["mae"] / 2.3, rtol=1e-12)
            for m in ("windfm_app", "windfm_weather"):
                assert 0.0 <= methods[m]["coverage_90"] <= 1.0
            assert methods[f"windfm_app_n{APP_SAMPLES}"]["n_samples"] == APP_SAMPLES
            assert "windfm_measured" not in methods
            assert set(results[h]["skill"]["windfm_app"]) == {
                "persistence", "climatology", "climatology_median", "blend", "archive_wind_curve"}
            assert set(results[h]["skill"]["windfm_app_clip"]) == {
                "persistence", "climatology", "climatology_median", "blend"}


class TestMeasuredHistoryResults:
    def test_attached_when_windows_and_baselines_match(self):
        *_, records, _ = _run()
        *_, results, records2, protocol = _run(_measured_payload(records))
        assert protocol["measured_results_consistency"]["windows_match"]
        m = results["24"]["methods"]["windfm_measured"]
        assert m["mae"] == 0.123
        skill = results["24"]["skill"]["windfm_weather"]["windfm_measured"]
        # the fake measured errors are half the app's, so the app's MAE skill is -1
        np.testing.assert_allclose(results["24"]["skill"]["windfm_app"]["windfm_measured"]["mae"]["skill"], -1.0)
        assert set(skill) == {"mae", "rmse", "crps"}

    def test_rejected_for_other_windows(self):
        *_, records, _ = _run()
        payload = _measured_payload(records)
        payload["windows"][EA.DATASET].pop()
        with pytest.raises(ValueError, match="different windows"):
            _run(payload)

    def test_rejected_when_baselines_differ(self):
        *_, records, _ = _run()
        payload = _measured_payload(records)
        payload["windows"][EA.DATASET][0]["24"]["abs_err_sum"]["persistence"] += 1e-6
        with pytest.raises(ValueError, match="Baseline errors differ"):
            _run(payload)
