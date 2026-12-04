"""Tests for src.evaluation.baselines (naive reference forecasts)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.baselines import (
    blend_forecast,
    climatology_crps,
    climatology_forecast,
    lag_autocorrelation,
    persistence_forecast,
    reference_statistics,
)


def _hourly(values, start="2019-01-01", drop=()):
    """Hourly series indexed by UTC time, with the given positions removed."""
    idx = pd.date_range(start, periods=len(values), freq="1h", tz="UTC")
    s = pd.Series(np.asarray(values, dtype=float), index=idx)
    return s.drop(s.index[list(drop)])


class TestPersistence:
    def test_repeats_last_value(self):
        out = persistence_forecast(np.array([0.1, 0.5, 1.7]), 4)
        np.testing.assert_array_equal(out, [1.7, 1.7, 1.7, 1.7])

    def test_length_is_horizon(self):
        assert persistence_forecast(np.array([2.0]), 168).shape == (168,)


class TestClimatology:
    def test_constant(self):
        np.testing.assert_array_equal(climatology_forecast(0.63, 3), [0.63, 0.63, 0.63])


class TestBlend:
    def test_rho_one_is_persistence(self):
        np.testing.assert_allclose(blend_forecast(2.0, 0.6, np.ones(5)), np.full(5, 2.0))

    def test_rho_zero_is_climatology(self):
        np.testing.assert_allclose(blend_forecast(2.0, 0.6, np.zeros(5)), np.full(5, 0.6))

    def test_intermediate(self):
        # 0.6 + 0.25 * (2.0 - 0.6) = 0.95
        np.testing.assert_allclose(blend_forecast(2.0, 0.6, np.array([0.25])), [0.95])

    def test_length_follows_rho(self):
        assert blend_forecast(1.0, 0.5, np.linspace(1, 0, 168)).shape == (168,)


class TestLagAutocorrelation:
    def test_sine_period_24(self):
        t = np.arange(24 * 200)
        rho = lag_autocorrelation(_hourly(np.sin(2 * np.pi * t / 24)), 24)
        assert abs(rho[11] - (-1.0)) < 0.01  # lag 12: half a period
        assert abs(rho[23] - 1.0) < 0.01  # lag 24: one period

    def test_ar1_matches_phi_power_k(self):
        rng = np.random.default_rng(0)
        phi, n = 0.9, 50_000
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal()
        rho = lag_autocorrelation(_hourly(x), 10)
        np.testing.assert_allclose(rho, phi ** np.arange(1, 11), atol=0.03)

    def test_missing_hours_skipped_pairwise(self):
        # Values 0, 2, _, 2, 0 (hour 2 missing): mean 1, centred -1, 1, _, 1, -1,
        # var 1. Lag-1 pairs with both hours present: (-1, 1) and (1, -1),
        # so rho(1) = mean(-1, -1) = -1.
        s = _hourly([0.0, 2.0, 99.0, 2.0, 0.0], drop=[2])
        np.testing.assert_allclose(lag_autocorrelation(s, 1), [-1.0])

    def test_unsorted_input(self):
        s = _hourly(np.sin(np.arange(500) / 5.0))
        np.testing.assert_allclose(
            lag_autocorrelation(s.sample(frac=1.0, random_state=0), 5),
            lag_autocorrelation(s, 5),
        )


class TestReferenceStatistics:
    def test_per_turbine_mean_and_rho(self):
        a = _hourly(np.full(48, 1.0) + np.sin(np.arange(48)))
        b = _hourly(np.full(48, 0.5))
        b.iloc[0] = 0.0  # non-constant so the variance is not zero
        df = pd.concat([
            pd.DataFrame({"time": a.index, "TurbID": "T01", "power": a.values}),
            pd.DataFrame({"time": b.index, "TurbID": "T02", "power": b.values}),
        ])
        stats = reference_statistics(df, max_lag=6)
        assert set(stats) == {"T01", "T02"}
        assert np.isclose(stats["T01"]["mean"], a.mean())
        assert np.isclose(stats["T02"]["mean"], b.mean())
        assert stats["T01"]["n_hours"] == 48
        assert stats["T01"]["rho"].shape == (6,)
        assert np.isclose(stats["T01"]["median"], a.median())
        np.testing.assert_array_equal(stats["T02"]["values"], np.sort(b.values))


class TestClimatologyCRPS:
    def test_matches_sample_crps(self):
        from src.evaluation.metrics import crps

        rng = np.random.default_rng(0)
        ref = np.sort(rng.gamma(1.5, 0.4, 300))
        y = rng.uniform(0, 2.3, 40)
        per_obs = climatology_crps(ref, y)
        assert per_obs.shape == (40,)
        np.testing.assert_allclose(per_obs.mean(), crps(y, np.tile(ref, (40, 1))))
        for i in (0, 17, 39):
            np.testing.assert_allclose(per_obs[i], crps(y[i : i + 1], ref[None, :]))

    def test_single_value_reference_is_absolute_error(self):
        np.testing.assert_allclose(
            climatology_crps(np.array([0.7]), np.array([0.2, 0.7, 2.0])), [0.5, 0.0, 1.3]
        )

    def test_observation_outside_reference_range(self):
        # Reference {0, 1}: E|X - y| at y = 3 is 2.5, E|X - X'| = 0.5
        np.testing.assert_allclose(climatology_crps(np.array([0.0, 1.0]), np.array([3.0])), [2.25])
