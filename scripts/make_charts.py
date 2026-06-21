"""Render speedup charts from results/*.json into results/charts/*.png.

Runs headless (Agg backend) so it works over ssh on the GPU box. One bar chart
per kernel (speedup vs size) plus a combined summary, embedded in the README and
the write-up.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS = os.path.join(ROOT, "results")
CHARTS = os.path.join(RESULTS, "charts")


def load():
    data = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        if os.path.basename(path) == "env.json":
            continue
        with open(path) as f:
            data.append(json.load(f))
    return data


def per_kernel_chart(payload):
    rows = payload["rows"]
    labels = [r["size"] for r in rows]
    speedups = [r["speedup"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, speedups, color="#4c72b0")
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1, label="PyTorch baseline")
    ax.set_title(f"{payload['kernel']} — Triton speedup vs PyTorch")
    ax.set_xlabel(payload["unit"])
    ax.set_ylabel("speedup (x)")
    ax.legend()
    for b, s in zip(bars, speedups):
        ax.text(b.get_x() + b.get_width() / 2, s, f"{s:.2f}x", ha="center", va="bottom")
    fig.tight_layout()
    out = os.path.join(CHARTS, f"{payload['kernel']}.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def summary_chart(data):
    fig, ax = plt.subplots(figsize=(7, 4))
    for payload in data:
        rows = payload["rows"]
        ax.plot(
            [r["size"] for r in rows],
            [r["speedup"] for r in rows],
            marker="o",
            label=payload["kernel"],
        )
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Triton speedup vs PyTorch — all kernels")
    ax.set_xlabel("size")
    ax.set_ylabel("speedup (x)")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(CHARTS, "summary.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    os.makedirs(CHARTS, exist_ok=True)
    data = load()
    if not data:
        raise SystemExit("no results/*.json found — run the kernels first")
    for payload in data:
        per_kernel_chart(payload)
    summary_chart(data)
