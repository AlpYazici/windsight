"""
Wrapper around the WindFM model and tokenizer for inference and fine-tuning access.

Loads pre-trained weights from local safetensors files and provides:
  - inference via the WindFMPredictor API (device chosen automatically
    unless given: MPS, then CUDA, then CPU)
  - direct access to model / tokenizer nn.Modules for fine-tuning
"""

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Make the WindFM package importable regardless of where we run from.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WINDFM_DIR = _PROJECT_ROOT / "WindFM"
if str(_WINDFM_DIR) not in sys.path:
    sys.path.insert(0, str(_WINDFM_DIR))

from model.windfm import WindFM, WindFMTokenizer, WindFMPredictor, calc_time_stamps  # noqa: E402


# Default local weight paths (relative to project root)
_DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "windfm"
_DEFAULT_TOKENIZER_PATH = _PROJECT_ROOT / "models" / "windfm-tokenizer"


def select_device(device: str | None = None) -> str:
    """Return *device* if one is given (other than "auto"), otherwise the
    first available of "mps", "cuda" and "cpu"."""
    if device and device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class WindFMWrapper:
    """High-level wrapper that owns a WindFM AR model + tokenizer pair."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        device: str | None = None,
        max_context: int = 512,
        clip: float = 5.0,
    ):
        self.device = select_device(device)
        self.max_context = max_context
        self.clip = clip

        model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        tokenizer_path = Path(tokenizer_path) if tokenizer_path else _DEFAULT_TOKENIZER_PATH

        # Load tokenizer (always from HF-format directory)
        self.tokenizer: WindFMTokenizer = WindFMTokenizer.from_pretrained(
            str(tokenizer_path)
        )

        # Load model: supports both HF directories and .pt checkpoints
        if model_path.is_file() and model_path.suffix in (".pt", ".pth"):
            import torch
            self.model: WindFM = WindFM.from_pretrained(str(_DEFAULT_MODEL_PATH))
            state_dict = torch.load(str(model_path), map_location="cpu", weights_only=False)
            self.model.load_state_dict(state_dict, strict=False)
        else:
            self.model: WindFM = WindFM.from_pretrained(str(model_path))

        self.tokenizer.to(self.device)
        self.model.to(self.device)
        self.tokenizer.eval()
        self.model.eval()

    # ------------------------------------------------------------------
    # Inference (batched sampling to avoid OOM)
    # ------------------------------------------------------------------
    # Max samples per forward pass. For a 168-hour forecast with ~250 hours of
    # context on an M5 Pro (MPS), 50 samples took ~21 s in passes of 10 and
    # ~14 s in one pass of 50 (~2.1 GB MPS driver memory); passes of 100 were
    # no faster per sample and used ~4.2 GB.
    _SAMPLES_PER_BATCH = 50

    def predict(
        self,
        df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int,
        T: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 1,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Run probabilistic AR inference in small batches to control memory.

        WindFM's auto_regressive_inference repeats all tensors sample_count
        times in GPU memory, so samples are drawn in batches of at most
        _SAMPLES_PER_BATCH and concatenated. A batch is also never larger
        than pred_len: WindFMPredictor.generate slices the sample axis with
        ``preds[:, -pred_len:, :]``, so one call returns at most pred_len
        samples.
        """
        import gc

        predictor = WindFMPredictor(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            max_context=self.max_context,
            clip=self.clip,
        )

        batch_size = min(self._SAMPLES_PER_BATCH, pred_len)
        all_dfs: list[pd.DataFrame] = []
        samples_done = 0

        while samples_done < sample_count:
            chunk = min(batch_size, sample_count - samples_done)
            chunk_df = predictor.predict(
                df=df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=T,
                top_k=top_k,
                top_p=top_p,
                sample_count=chunk,
                verbose=(verbose and samples_done == 0),
            )
            # Rename columns to avoid clashes when concatenating
            chunk_df.columns = [
                f"pred-{samples_done + i}" for i in range(chunk)
            ]
            all_dfs.append(chunk_df)
            samples_done += chunk

            # Free MPS memory between batches
            if self.device == "mps":
                torch.mps.empty_cache()
            gc.collect()

        return pd.concat(all_dfs, axis=1)

    # ------------------------------------------------------------------
    # Fine-tuning helpers
    # ------------------------------------------------------------------
    def get_model(self) -> WindFM:
        """Return the AR Transformer model (for fine-tuning)."""
        return self.model

    def get_tokenizer(self) -> WindFMTokenizer:
        """Return the tokenizer (should be frozen during fine-tuning)."""
        return self.tokenizer

    def freeze_tokenizer(self) -> None:
        """Freeze all tokenizer parameters so they are not updated."""
        self.tokenizer.eval()
        for param in self.tokenizer.parameters():
            param.requires_grad = False

    def unfreeze_model(self) -> None:
        """Ensure all AR model parameters are trainable."""
        self.model.train()
        for param in self.model.parameters():
            param.requires_grad = True
