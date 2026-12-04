"""Tests for the evaluation window grid in scripts/evaluate.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)

T0 = pd.Timestamp("2020-01-01", tz="UTC")


def _turbine(n_hours, drop=()):
    times = pd.date_range(T0, periods=n_hours, freq="1h")
    df = pd.DataFrame({"time": times, "power": np.arange(n_hours, dtype=float)})
    return df.drop(index=list(drop)).reset_index(drop=True)


def _hour(df, pos):
    return int((df["time"].iloc[pos] - T0) / pd.Timedelta(hours=1))


class TestSelectWindows:
    def test_grid_on_complete_data(self):
        df = _turbine(100)
        positions, n_grid = evaluate.select_windows(df, T0, lookback=10, horizon=5, stride=20, offset=0)
        # origins at hours 10, 30, 50, 70, 90 (90 + 5 - 1 = 94 <= 99)
        assert n_grid == 5
        assert [_hour(df, p) + 10 for p in positions] == [10, 30, 50, 70, 90]

    def test_context_ends_right_before_forecast(self):
        df = _turbine(100)
        positions, _ = evaluate.select_windows(df, T0, lookback=10, horizon=5, stride=20, offset=3)
        for p in positions:
            ctx = df.iloc[p : p + 10]
            gt = df.iloc[p + 10 : p + 15]
            assert len(ctx) == 10 and len(gt) == 5
            assert gt["time"].iloc[0] - ctx["time"].iloc[-1] == pd.Timedelta(hours=1)
            assert (gt["time"].diff().dropna() == pd.Timedelta(hours=1)).all()

    def test_offset_shifts_origins(self):
        df = _turbine(100)
        positions, _ = evaluate.select_windows(df, T0, lookback=10, horizon=5, stride=20, offset=7)
        assert [_hour(df, p) + 10 for p in positions] == [17, 37, 57, 77]

    def test_window_with_missing_hour_is_dropped(self):
        # Hour 33 is missing: it lies in the window with origin 30 (hours 20-34)
        df = _turbine(100, drop=[33])
        positions, n_grid = evaluate.select_windows(df, T0, lookback=10, horizon=5, stride=20, offset=0)
        assert n_grid == 5
        assert [_hour(df, p) + 10 for p in positions] == [10, 50, 70, 90]

    def test_gap_in_context_is_dropped(self):
        # Hour 42 lies in the context of the window with origin 50 (hours 40-54)
        df = _turbine(100, drop=[42])
        positions, _ = evaluate.select_windows(df, T0, lookback=10, horizon=5, stride=20, offset=0)
        assert [_hour(df, p) + 10 for p in positions] == [10, 30, 70, 90]

    def test_no_window_past_end(self):
        df = _turbine(30)
        positions, n_grid = evaluate.select_windows(df, T0, lookback=10, horizon=21, stride=20, offset=0)
        assert positions == [] and n_grid == 0


def test_saved_model_paths_are_relative_to_project_root():
    root = evaluate.PROJECT_ROOT
    assert evaluate._relative_to_root(root / "models" / "windfm") == "models/windfm"
    assert evaluate._relative_to_root(Path("/elsewhere/windfm")) == "/elsewhere/windfm"
