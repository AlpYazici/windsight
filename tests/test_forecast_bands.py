"""The app's forecast bands come from WindFM samples: P50 is the median and
P5..P95 are empirical percentiles of the sampled futures, after each sample is
clipped to [0, rated power] and zeroed outside cut-in/cut-out. Weather and the
model are replaced by fakes, so neither the network nor the weights are used."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.turbine_db import get_turbine  # noqa: E402
from src.pipeline import predictor as P  # noqa: E402

TURBINE = "Siemens SWT-2.3-VS-82"
SPEC = get_turbine(TURBINE)
HOURS = P.FORECAST_HOURS
N = 40


def _weather() -> pd.DataFrame:
    """240 past and 168 future hours; 10 m/s except three calm future hours."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    times = pd.date_range(now - pd.Timedelta(hours=239), periods=240 + HOURS, freq="h")
    wind = np.full(len(times), 10.0)
    wind[250:253] = SPEC.cut_in_speed_ms - 2.0
    return pd.DataFrame({
        "time": times, "wind_speed": wind, "wind_direction": 200.0, "power": np.nan,
        "density": 1.225, "temperature": 280.0, "pressure": 98000.0,
    })


class FakeWrapper:
    """Returns fixed samples (MW, shape (hours, n)) instead of running WindFM."""

    def __init__(self, samples_mw: np.ndarray):
        self.samples_mw = samples_mw
        self.requested = []

    def predict(self, df, x_timestamp, y_timestamp, pred_len, sample_count, **kwargs):
        self.requested.append(sample_count)
        assert self.samples_mw.shape == (pred_len, sample_count)
        return pd.DataFrame(self.samples_mw, index=y_timestamp,
                            columns=[f"pred-{i}" for i in range(sample_count)])


def _run(samples_mw: np.ndarray):
    fake = FakeWrapper(samples_mw)
    with mock.patch.object(P, "fetch_weather", return_value=_weather()), \
            mock.patch.object(P, "get_elevation", return_value=100.0), \
            mock.patch.object(P, "WindFMWrapper", return_value=fake):
        result = P.predict(57.5, -3.07, TURBINE, sample_count=samples_mw.shape[1])
    return result, fake


def _band(result, lo="P5", hi="P95") -> np.ndarray:
    return np.array(result.power_kw[hi]) - np.array(result.power_kw[lo])


def _calm(result) -> np.ndarray:
    return np.array(result.weather["wind_speed"]) < SPEC.cut_in_speed_ms


def _spread_samples(half_spread_mw: float, seed: int = 0) -> np.ndarray:
    """Per hour: 1.0 MW +/- half_spread, evenly spaced, in a shuffled order."""
    rng = np.random.default_rng(seed)
    base = 1.0 + half_spread_mw * np.linspace(-1.0, 1.0, N)
    return np.stack([rng.permutation(base) for _ in range(HOURS)])


class TestBandsComeFromSamples:
    def test_percentiles_are_those_of_the_constrained_samples(self):
        rng = np.random.default_rng(1)
        samples = rng.normal(1.2, 0.8, size=(HOURS, N))  # some < 0 and > rated
        samples[:, 0] = 2.0  # a first draw far from the median
        result, fake = _run(samples)

        expected = np.clip(samples * 1000.0, 0.0, SPEC.rated_power_kw)
        calm = _calm(result)
        assert calm.sum() == 3
        expected[calm] = 0.0
        for p in P.PERCENTILES:
            np.testing.assert_allclose(result.power_kw[f"P{p}"],
                                       np.percentile(expected, p, axis=1), atol=0.006)
        assert not np.allclose(result.power_kw["P50"], expected[:, 0], atol=1.0)
        assert fake.requested == [N]
        assert result.n_samples == N

    def test_band_width_follows_sample_spread(self):
        narrow, _ = _run(_spread_samples(0.05))
        wide, _ = _run(_spread_samples(0.5))
        calm = _calm(narrow)
        assert np.all(_band(narrow)[~calm] > 0)
        np.testing.assert_allclose(_band(wide)[~calm], 10 * _band(narrow)[~calm], rtol=1e-3)
        np.testing.assert_allclose(wide.power_kw["P50"], narrow.power_kw["P50"], atol=0.006)

    def test_identical_samples_give_zero_width(self):
        result, _ = _run(_spread_samples(0.0))
        assert np.all(_band(result) == 0)
        assert np.all(_band(result, "P25", "P75") == 0)

    def test_median_inside_band_and_within_physical_limits(self):
        rng = np.random.default_rng(2)
        result, _ = _run(rng.normal(1.5, 1.5, size=(HOURS, N)))
        q = np.array([result.power_kw[f"P{p}"] for p in P.PERCENTILES])
        assert np.all(np.diff(q, axis=0) >= 0)  # P5 <= P25 <= P50 <= P75 <= P95
        assert q.min() >= 0 and q.max() <= SPEC.rated_power_kw
        assert np.all(q[:, _calm(result)] == 0)
        assert np.any(q[-1] == SPEC.rated_power_kw) and np.any(q[0] == 0)


class TestSampleCount:
    def test_too_few_samples_rejected_before_any_work(self):
        for count in (1, P.MIN_SAMPLE_COUNT - 1):
            fetch = mock.Mock()
            with mock.patch.object(P, "fetch_weather", fetch), \
                    mock.patch.object(P, "WindFMWrapper") as wrapper:
                with pytest.raises(ValueError, match="at least"):
                    P.predict(57.5, -3.07, TURBINE, sample_count=count)
            fetch.assert_not_called()
            wrapper.assert_not_called()

    def test_default_is_a_valid_sample_count(self):
        assert P.SAMPLE_COUNT >= P.MIN_SAMPLE_COUNT
