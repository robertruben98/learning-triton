"""Capture the exact hardware + library versions into results/env.json.

Reproducibility is the whole point of a public benchmark: a speedup number is
only meaningful next to the GPU and the torch/triton versions that produced it.
This runs on the GPU machine and is embedded in the write-up.
"""

import json
import os

import torch
import triton


def collect():
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "capability": ".".join(map(str, torch.cuda.get_device_capability(0)))
        if torch.cuda.is_available()
        else "none",
    }


if __name__ == "__main__":
    env = collect()
    for k, v in env.items():
        print(f"{k:12} {v}")
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "env.json"), "w") as f:
        json.dump(env, f, indent=2)
