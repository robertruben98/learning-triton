"""Kernel 2 — Fused softmax (row-wise).

Naive softmax in PyTorch reads/writes the whole matrix several times (max, exp,
sum, divide). Triton fuses the entire row into one kernel: load the row once,
do max/exp/sum/divide in registers, write once. This is where fusion starts to
pay off because the op is memory-bound and we cut the memory traffic.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.bench import bench, check, write_results


@triton.jit
def softmax_kernel(
    out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    in_ptrs = in_ptr + row * in_row_stride + col_offsets
    x = tl.load(in_ptrs, mask=mask, other=-float("inf"))
    # numerically stable softmax, all in registers
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    denom = tl.sum(num, axis=0)
    out = num / denom
    out_ptrs = out_ptr + row * out_row_stride + col_offsets
    tl.store(out_ptrs, out, mask=mask)


def softmax_triton(x):
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block_size
    )
    return out


def main():
    torch.manual_seed(0)
    sizes = []
    for n_cols in [256, 1024, 4096, 16384]:
        x = torch.randn(2048, n_cols, device="cuda")
        ref = torch.softmax(x, axis=1)
        check(f"softmax[{n_cols}]", softmax_triton(x), ref)
        sizes.append(
            (
                str(n_cols),
                (lambda x=x: softmax_triton(x)),
                (lambda x=x: torch.softmax(x, axis=1)),
            )
        )
    payload = bench("fused_softmax", sizes, unit="n_cols")
    write_results(payload, "02_fused_softmax.json")


if __name__ == "__main__":
    main()
