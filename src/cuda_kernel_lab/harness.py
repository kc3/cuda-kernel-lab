"""Shared harness: build a kernel, time it, and check it against a PyTorch reference.

Each kernel lives in ``kernels/<NN_name>/`` with one or more ``.cu`` files that expose functions
through ``PYBIND11_MODULE`` (see ``kernels/00_vector_add`` once it lands). Typical use::

    ext = load_kernel("00_vector_add")
    out = ext.vector_add(a, b)
    check(out, a + b)
    print(time_kernel(lambda: ext.vector_add(a, b)))
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType

import torch

KERNELS_DIR = Path(__file__).resolve().parents[2] / "kernels"


@dataclass(frozen=True)
class Timing:
    """Kernel time in milliseconds over ``iters`` timed runs."""

    median_ms: float
    min_ms: float
    iters: int

    def throughput_gbs(self, bytes_moved: int) -> float:
        """Effective bandwidth in GB/s, using the median time."""
        return bytes_moved / (self.median_ms * 1e-3) / 1e9

    def tflops(self, flops: int) -> float:
        """Achieved TFLOP/s, using the median time."""
        return flops / (self.median_ms * 1e-3) / 1e12


@cache
def load_kernel(name: str, *, verbose: bool = False) -> ModuleType:
    """Compile (cached by PyTorch) and import every ``.cu``/``.cpp`` file in ``kernels/<name>/``."""
    from torch.utils.cpp_extension import load

    src_dir = KERNELS_DIR / name
    sources = sorted(str(p) for p in src_dir.glob("*") if p.suffix in {".cu", ".cpp"})
    if not sources:
        raise FileNotFoundError(f"no .cu or .cpp sources in {src_dir}")
    return load(
        name=f"ckl_{name}",
        sources=sources,
        extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math", "-arch=sm_89"],
        verbose=verbose,
    )


def time_kernel(fn: Callable[[], object], *, warmup: int = 10, iters: int = 100) -> Timing:
    """Time ``fn`` with CUDA events, one event pair per run, after ``warmup`` untimed runs."""
    if not torch.cuda.is_available():
        raise RuntimeError("time_kernel needs a CUDA device")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return Timing(median_ms=statistics.median(times), min_ms=min(times), iters=iters)


def check(
    out: torch.Tensor, ref: torch.Tensor, *, atol: float | None = None, rtol: float | None = None
) -> None:
    """Assert ``out`` matches ``ref`` (shape, dtype, values). Defaults follow the dtype."""
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
