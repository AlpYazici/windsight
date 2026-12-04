"""Failure behaviour of the FastAPI service: when the model cannot run, /forecast
must answer with an error and no numbers; demo data only appears when demo mode
is switched on, and is labelled. The endpoints are called directly, so neither
the model nor the network is used."""

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_api(name: str = "windsight_api"):
    """Load the repository's api.py by path; a plain ``import api`` can pick up
    the src/api package when src/ is on sys.path (scripts/evaluate.py adds it)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "api.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


api = _load_api()
REQUEST = api.ForecastRequest(lat=57.5, lon=-3.07, turbine_model="Vestas V90-2.0")


def _call(coro):
    return asyncio.run(coro)


def _http_error(coro) -> HTTPException:
    try:
        asyncio.run(coro)
    except HTTPException as exc:
        return exc
    raise AssertionError("no HTTPException raised")


def _fake_result(hours: int = 168):
    flat = [1000.0] * hours
    return SimpleNamespace(
        timestamps=[f"2026-01-01T{h % 24:02d}:00Z" for h in range(hours)],
        power_kw={k: flat for k in ("P5", "P25", "P50", "P75", "P95")},
        daily_energy_mwh=[24.0] * 7,
        capacity_factor=0.5,
        generated_at="2026-01-01T00:00Z",
        n_samples=30,
    )


class TestForecastFailure:
    def test_model_failure_returns_503_and_no_demo_numbers(self):
        demo = mock.Mock()
        with mock.patch.object(api, "DEMO_MODE", False), \
                mock.patch.object(api, "_PIPELINE_AVAILABLE", True), \
                mock.patch.object(api, "predict", side_effect=RuntimeError("Failed to load WindFM model: boom")), \
                mock.patch.object(api, "_generate_mock_forecast", demo):
            err = _http_error(api.forecast(REQUEST))
        assert err.status_code == 503
        assert "boom" in err.detail
        demo.assert_not_called()

    def test_pipeline_import_failure_returns_503(self):
        demo = mock.Mock()
        with mock.patch.object(api, "DEMO_MODE", False), \
                mock.patch.object(api, "_PIPELINE_AVAILABLE", False), \
                mock.patch.object(api, "_PIPELINE_ERROR", "ModuleNotFoundError: No module named 'torch'"), \
                mock.patch.object(api, "_generate_mock_forecast", demo):
            err = _http_error(api.forecast(REQUEST))
        assert err.status_code == 503
        assert "No module named 'torch'" in err.detail
        demo.assert_not_called()

    def test_health_reports_unavailable_pipeline(self):
        with mock.patch.object(api, "DEMO_MODE", False), \
                mock.patch.object(api, "_PIPELINE_AVAILABLE", False), \
                mock.patch.object(api, "_PIPELINE_ERROR", "ImportError: x"):
            body = _call(api.health())
        assert body["status"] == "degraded"
        assert body["pipeline_available"] is False
        assert body["pipeline_error"] == "ImportError: x"
        assert body["demo_mode"] is False

    def test_unknown_turbine_returns_404(self):
        req = api.ForecastRequest(lat=0.0, lon=0.0, turbine_model="FakeTurbine XYZ-9000")
        assert _http_error(api.forecast(req)).status_code == 404


class TestForecastSuccess:
    def test_model_forecast_is_labelled_windfm(self):
        with mock.patch.object(api, "DEMO_MODE", False), \
                mock.patch.object(api, "_PIPELINE_AVAILABLE", True), \
                mock.patch.object(api, "predict", return_value=_fake_result()), \
                mock.patch.object(api, "get_elevation", return_value=250.0):
            resp = _call(api.forecast(REQUEST))
        assert resp.source == "windfm"
        assert resp.notice is None
        assert len(resp.forecast) == 168
        assert resp.forecast[0].p50 == 1000.0
        assert resp.n_samples == 30
        assert "median" in resp.band_method and "30 sampled WindFM forecasts" in resp.band_method


class TestDemoMode:
    def test_off_by_default(self):
        env = {k: v for k, v in os.environ.items() if k != "WINDSIGHT_DEMO_MODE"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert _load_api("windsight_api_default_env").DEMO_MODE is False

    def test_on_only_when_set(self):
        with mock.patch.dict(os.environ, {"WINDSIGHT_DEMO_MODE": "1"}):
            assert _load_api("windsight_api_demo_env").DEMO_MODE is True

    def test_demo_output_is_labelled_and_skips_the_model(self):
        model = mock.Mock()
        with mock.patch.object(api, "DEMO_MODE", True), \
                mock.patch.object(api, "predict", model), \
                mock.patch.object(api, "fetch_forecast", side_effect=RuntimeError("offline")), \
                mock.patch.object(api, "get_elevation", side_effect=RuntimeError("offline")):
            resp = _call(api.forecast(REQUEST))
        model.assert_not_called()
        assert resp.source == "demo"
        assert resp.notice and resp.notice.startswith("DEMO DATA")
        assert len(resp.forecast) == 168
        assert resp.n_samples is None
        assert resp.band_method.startswith("Not sampled")

