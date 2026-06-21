# Does Triton actually beat PyTorch? Four kernels, measured

*A from-scratch tour of [Triton](https://triton-lang.org) — writing four GPU
kernels and benchmarking them against plain PyTorch on an RTX 5070 Ti.*

## Why Triton

Writing fast GPU code has traditionally meant writing CUDA C++: managing shared
memory, thread blocks, and memory coalescing by hand. Triton is a Python DSL plus
a compiler (built on MLIR) that aims to give you that performance while you write
something that looks like NumPy with explicit blocks. It is the kernel language
behind a lot of `torch.compile` and powers production FlashAttention variants.

The claim is strong — "maximal throughput without CUDA" — so this is a test of it.
I wrote four kernels spanning the difficulty curve and measured each against the
PyTorch operation a normal user would call instead.

## Setup

All numbers come from one machine. The exact environment is captured
programmatically in `results/env.json` so the run is reproducible:

<!-- ENV:START — filled from results/env.json -->
_Pending first run._
<!-- ENV:END -->

Method, for every kernel:

1. **Correctness first.** The Triton output is checked against the PyTorch
   reference with `torch.allclose`. A mismatch aborts the script — a speedup on a
   wrong answer is worthless.
2. **Timing.** Both implementations are timed with `triton.testing.do_bench`,
   which handles warmup and takes the median over many runs, across several input
   sizes.
3. **Same API level.** Triton is compared against what you'd actually type in
   PyTorch (`torch.softmax`, `torch.matmul`, `scaled_dot_product_attention`) — not
   a deliberately naive baseline.

## The kernels

**1 — Vector add.** The "hello world": a grid of programs, each adding one block
with a bounds mask. Element-wise add is purely memory-bound, so this is a sanity
check on the programming model, not a place to expect a win.

**2 — Fused softmax.** Naive softmax touches the matrix several times (max, exp,
sum, divide). The Triton kernel loads each row once, does all of it in registers,
and writes once. This is the first place fusion can cut memory traffic.

**3 — Matmul.** Tiled matrix multiply with a K-loop accumulator and
`@triton.autotune` choosing the tile sizes and pipeline stages per shape. The
question is how close a Python kernel gets to vendor cuBLAS.

**4 — FlashAttention.** The flagship case. Standard attention materializes the
full N×N score matrix in HBM — the memory wall for long sequences. FlashAttention
keeps the softmax *online* (running max and sum) and never writes that matrix,
streaming K/V blocks through SRAM. Measured against PyTorch's own fused
`scaled_dot_product_attention`.

## Results

<!-- RESULTS:START — filled from results/*.json + results/charts/*.png -->
_Pending first run. Per-kernel charts and a combined summary are generated into
`results/charts/`._
<!-- RESULTS:END -->

## What the numbers say

<!-- ANALYSIS:START — written once results are in -->
_To be written after the run. Expected shape of the story: vector add ≈ parity
(memory-bound, nothing to fuse); softmax shows a clear fusion win; matmul lands
somewhere near cuBLAS depending on shape; attention is where Triton's design pays
off most at longer sequence lengths._
<!-- ANALYSIS:END -->

## When is Triton worth it?

<!-- CONCLUSION:START -->
_To be written after the run._
<!-- CONCLUSION:END -->

## Reproduce

Everything needed is in the repo: `pip install` the right PyTorch build, then run
the kernels. Full steps in the [README](../README.md).
