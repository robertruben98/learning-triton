# learning-triton

Learning [Triton](https://triton-lang.org) by writing four GPU kernels — from a
one-line vector add up to FlashAttention — and **measuring** whether they
actually beat plain PyTorch, on real hardware.

Triton lets you write GPU kernels in Python and compiles them (via MLIR) down to
fast GPU code. The promise is "CUDA-level performance without writing CUDA." This
repo checks that promise with numbers instead of taking it on faith.

> Hardware: **NVIDIA RTX 5070 Ti** (Blackwell, sm_120) · PyTorch nightly cu128.
> Exact versions are captured in [`results/env.json`](results/env.json).

## The four kernels

| # | Kernel | What it teaches | Baseline it's measured against |
|---|--------|-----------------|-------------------------------|
| 1 | [`vector_add`](kernels/01_vector_add.py) | The programming model: grid, `program_id`, blocks, masks | `x + y` |
| 2 | [`fused_softmax`](kernels/02_fused_softmax.py) | Fusion — one pass over the row instead of several | `torch.softmax` |
| 3 | [`matmul`](kernels/03_matmul.py) | Tiling + `@triton.autotune` to approach cuBLAS | `torch.matmul` |
| 4 | [`fused_attention`](kernels/04_fused_attention.py) | FlashAttention online softmax, no N×N scores in HBM | `scaled_dot_product_attention` |

Each kernel script does the same three things so the numbers are comparable:
**(1)** runs the Triton kernel, **(2)** checks it against the PyTorch reference with
`torch.allclose` (a mismatch aborts — we never benchmark a wrong result), and
**(3)** times both with `triton.testing.do_bench` across several sizes, writing
`results/<kernel>.json`.

## Results

<!-- RESULTS:START — this section is filled in from results/*.json after the first run -->
_Not yet populated. Run the benchmarks (below), then this table and the charts in
`results/charts/` are generated from `results/*.json`._
<!-- RESULTS:END -->

## Reproduce this

You need an NVIDIA GPU.

```bash
# 1. install PyTorch (which bundles Triton) — pick the CUDA build for your GPU.
#    Blackwell (RTX 50xx) needs the cu128 nightly:
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
#    older GPUs: pip install torch
pip install -r requirements.txt

# 2. run one kernel...
python kernels/01_vector_add.py
# ...or all of them + the env report + charts
python common/env_report.py
for k in kernels/*.py; do python "$k"; done
python scripts/make_charts.py
```

### Running on a remote GPU box

`run.sh` syncs this repo to a machine reachable via the `torre` ssh alias, runs
there, and pulls `results/` back. `./run.sh all` runs everything; `./run.sh 03_matmul`
runs one. It uses your local ssh config — no credentials are stored in the repo.

## Write-up

The narrative analysis — setup, method, what the numbers mean, and when Triton is
worth reaching for — lives in [`writeup/article.md`](writeup/article.md).

## License

MIT — see [LICENSE](LICENSE).
