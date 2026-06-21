"""Shared benchmarking helpers: correctness check + timing + speedup.

Every kernel script imports `check` and `bench` so the four kernels are measured
the same way and emit identical JSON, which the chart script and the write-up
consume. Keeping this logic in one place is what makes the numbers comparable.
"""

import json
import os

import torch
import triton


def check(name, out, ref, atol=1e-2, rtol=1e-2):
    """Assert the Triton output matches the PyTorch reference.

    Benchmarking an incorrect kernel is meaningless, so a mismatch aborts loudly
    instead of printing a misleading speedup.
    """
    max_diff = (out - ref).abs().max().item()
    ok = torch.allclose(out, ref, atol=atol, rtol=rtol)
    status = "PASS" if ok else "FAIL"
    print(f"[{name}] correctness: {status} (max diff {max_diff:.3e})")
    if not ok:
        raise SystemExit(
            f"[{name}] correctness FAILED (max diff {max_diff:.3e}) — refusing to benchmark"
        )
    return max_diff


def bench(name, sizes, unit="elements"):
    """Time both implementations across `sizes` and return a serializable dict.

    `sizes` is a list of (label, triton_thunk, torch_thunk) entries built by the
    caller, where each thunk is a zero-arg callable that runs one invocation.
    """
    rows = []
    for label, t_thunk, ref_thunk in sizes:
        ms_triton = triton.testing.do_bench(t_thunk)
        ms_torch = triton.testing.do_bench(ref_thunk)
        speedup = ms_torch / ms_triton
        rows.append(
            {
                "size": label,
                "ms_torch": ms_torch,
                "ms_triton": ms_triton,
                "speedup": speedup,
            }
        )
        print(
            f"[{name}] {unit}={label:<12} "
            f"torch: {ms_torch:8.4f} ms | triton: {ms_triton:8.4f} ms | "
            f"speedup {speedup:5.2f}x"
        )
    return {"kernel": name, "unit": unit, "rows": rows}


def write_results(payload, filename):
    """Write a kernel's result dict to results/<filename> next to the repo root."""
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{payload['kernel']}] wrote {path}")
