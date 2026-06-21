"""Kernel 4 — Fused attention (FlashAttention forward).

The flagship Triton use case. Naive attention materializes the full N x N scores
matrix in HBM, which is the memory wall for long sequences. FlashAttention keeps
the softmax online (running max + running sum) and never writes the scores
matrix — it streams K/V blocks and accumulates in SRAM. We benchmark the Triton
kernel against PyTorch's `scaled_dot_product_attention` (itself a fused backend).

Forward only, non-causal, fp16. Compared at the API level the user would call.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.bench import bench, check, write_results


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    sm_scale,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,
    Z,
    H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    o_base = Out + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    # online softmax state
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504  # 1/ln(2): use exp2 for speed

    for start_n in range(0, N_CTX, BLOCK_N):
        n_idx = start_n + offs_n
        k_ptrs = k_base + n_idx[None, :] * stride_kn + offs_d[:, None] * stride_kk
        v_ptrs = v_base + n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs, mask=n_idx[None, :] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=n_idx[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, k) * qk_scale
        qk = tl.where(n_idx[None, :] < N_CTX, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def attention_triton(q, k, v, sm_scale, block_m=64, block_n=64):
    Z, H, N_CTX, HEAD_DIM = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(N_CTX, block_m), Z * H)
    _attn_fwd[grid](
        q,
        k,
        v,
        sm_scale,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        Z,
        H,
        N_CTX,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=HEAD_DIM,
    )
    return o


def main():
    torch.manual_seed(0)
    Z, H, HEAD_DIM = 4, 8, 64
    sm_scale = 1.0 / (HEAD_DIM**0.5)
    sizes = []
    for n_ctx in [512, 1024, 2048, 4096]:
        shape = (Z, H, n_ctx, HEAD_DIM)
        q = torch.randn(shape, device="cuda", dtype=torch.float16)
        k = torch.randn(shape, device="cuda", dtype=torch.float16)
        v = torch.randn(shape, device="cuda", dtype=torch.float16)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=sm_scale)
        check(
            f"attention[{n_ctx}]",
            attention_triton(q, k, v, sm_scale),
            ref,
            atol=2e-2,
            rtol=0,
        )
        sizes.append(
            (
                str(n_ctx),
                (lambda q=q, k=k, v=v: attention_triton(q, k, v, sm_scale)),
                (
                    lambda q=q, k=k, v=v: (
                        torch.nn.functional.scaled_dot_product_attention(
                            q, k, v, scale=sm_scale
                        )
                    )
                ),
            )
        )
    payload = bench("fused_attention", sizes, unit="seq_len")
    write_results(payload, "04_fused_attention.json")


if __name__ == "__main__":
    main()
