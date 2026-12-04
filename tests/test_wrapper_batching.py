"""WindFMWrapper draws samples in batches: large batches for speed, but never
more than pred_len per call, because WindFMPredictor.generate slices the
sample axis to pred_len. WindFMPredictor is replaced by a fake, so no weights
are loaded."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import windfm_wrapper as W  # noqa: E402


class FakePredictor:
    """Mimics WindFMPredictor, including its slicing of the sample axis to
    pred_len (one call returns at most pred_len samples)."""

    calls = []

    def __init__(self, **kwargs):
        pass

    def predict(self, df, x_timestamp, y_timestamp, pred_len, sample_count, **kwargs):
        FakePredictor.calls.append(sample_count)
        n = min(sample_count, pred_len)
        return pd.DataFrame(np.zeros((pred_len, n)), columns=[f"pred-{i}" for i in range(n)])


class TestWrapperBatching:
    def _sample(self, pred_len: int, sample_count: int) -> pd.DataFrame:
        wrapper = object.__new__(W.WindFMWrapper)
        wrapper.model = wrapper.tokenizer = None
        wrapper.device, wrapper.max_context, wrapper.clip = "cpu", 512, 5.0
        FakePredictor.calls = []
        with mock.patch.object(W, "WindFMPredictor", FakePredictor):
            return wrapper.predict(df=None, x_timestamp=None, y_timestamp=None,
                                   pred_len=pred_len, sample_count=sample_count, verbose=False)

    def test_batches_never_exceed_pred_len(self):
        out = self._sample(pred_len=24, sample_count=60)
        assert FakePredictor.calls == [24, 24, 12]
        assert out.shape == (24, 60) and out.columns.is_unique

    def test_seven_day_forecast_uses_large_batches(self):
        out = self._sample(pred_len=168, sample_count=60)
        assert FakePredictor.calls == [W.WindFMWrapper._SAMPLES_PER_BATCH, 60 - W.WindFMWrapper._SAMPLES_PER_BATCH]
        assert out.shape == (168, 60)
