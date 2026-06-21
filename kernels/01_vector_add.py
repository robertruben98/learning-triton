"""Kernel 1 — Vector add: the "hello world" of Triton.

Teaches the core programming model: a grid of programs, each handling one block
of the data, using `program_id` to find its slice and a mask to stay in bounds.
Element-wise add is memory-bound, so we don't expect to beat PyTorch here — the
point is the mechanics and confirming Triton matches eager output.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.bench import bench, check, write_results

BLOCK_SIZE = 1024


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements  # guard the tail block
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def add_triton(x, y):
    out = torch.empty_like(x)
    n = out.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


def main():
    torch.manual_seed(0)
    sizes = []
    for n in [2**16, 2**20, 2**24, 2**26]:
        x = torch.rand(n, device="cuda")
        y = torch.rand(n, device="cuda")
        check(f"vector_add[{n}]", add_triton(x, y), x + y)
        sizes.append(
            (str(n), (lambda x=x, y=y: add_triton(x, y)), (lambda x=x, y=y: x + y))
        )
    payload = bench("vector_add", sizes, unit="n")
    write_results(payload, "01_vector_add.json")


if __name__ == "__main__":
    main()
