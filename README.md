# cuda-kernel-lab

CUDA kernels written from scratch, from vector add to FlashAttention, each checked against PyTorch and benchmarked on an NVIDIA L4 (Ada, `sm_89`). It's the CUDA ramp for [dialogue-rl](https://github.com/kc3/dialogue-rl); the final attention kernel is used in that engine.

## Progression

| # | Kernel | Steps | Reference | Result |
|---|---|---|---|---|
| 00 | Vector add | naive | `a + b` | |
| 01 | Reduction | naive → shared memory → warp shuffle → multi-block | `torch.sum` | |
| 02 | Softmax | 3-pass → online 1-pass; LayerNorm forward | `torch.softmax` | |
| 03 | SGEMM | Boehm worklog kernels 1 → 6 → 10 (coalescing, tiling, vectorized loads, warptiling) | cuBLAS | |
| 04 | Tensor-core GEMM | bf16 WMMA → `mma.sync` m16n8k16 | cuBLAS | |
| 05 | FlashAttention | naive → tiled online softmax → FA-2 partitioning → causal skip → `mma.sync` → `cp.async`; then backward | `F.scaled_dot_product_attention` | |

Each `kernels/NN_name/` gets its own `% of reference` table and notes in `worklog/`.

## Use

```bash
uv sync
uv run pytest            # GPU tests skip without a CUDA device
```

```python
from cuda_kernel_lab import load_kernel, time_kernel, check

ext = load_kernel("00_vector_add")  # compiles kernels/00_vector_add/*.cu for sm_89
out = ext.vector_add(a, b)
check(out, a + b)
print(time_kernel(lambda: ext.vector_add(a, b)))
```

## License

MIT
