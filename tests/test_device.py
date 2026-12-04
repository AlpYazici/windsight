"""Automatic compute-device selection for WindFM inference."""

from unittest import mock

from src.models.windfm_wrapper import select_device


class TestDeviceSelection:
    def test_order_mps_cuda_cpu(self):
        mps = "torch.backends.mps.is_available"
        cuda = "torch.cuda.is_available"
        with mock.patch(mps, return_value=True), mock.patch(cuda, return_value=True):
            assert select_device() == "mps"
        with mock.patch(mps, return_value=False), mock.patch(cuda, return_value=True):
            assert select_device() == "cuda"
        with mock.patch(mps, return_value=False), mock.patch(cuda, return_value=False):
            assert select_device() == "cpu"
            assert select_device("auto") == "cpu"

    def test_explicit_device_is_kept(self):
        with mock.patch("torch.backends.mps.is_available", return_value=True):
            assert select_device("cpu") == "cpu"
