import pytest
import torch

from cuda_kernel_lab import Timing, check, load_kernel, time_kernel

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def test_check_passes_on_equal() -> None:
    x = torch.randn(64)
    check(x, x.clone())


def test_check_fails_on_mismatch() -> None:
    with pytest.raises(AssertionError):
        check(torch.zeros(4), torch.ones(4))


def test_timing_math() -> None:
    t = Timing(median_ms=1.0, min_ms=0.9, iters=10)
    assert t.throughput_gbs(1_000_000_000) == pytest.approx(1000.0)
    assert t.tflops(10**12) == pytest.approx(1000.0)


def test_load_kernel_missing_dir() -> None:
    with pytest.raises(FileNotFoundError):
        load_kernel("does_not_exist")


@needs_gpu
def test_time_kernel_runs() -> None:
    a = torch.randn(1 << 20, device="cuda")
    t = time_kernel(lambda: a + a, warmup=2, iters=5)
    assert t.iters == 5 and t.median_ms > 0
