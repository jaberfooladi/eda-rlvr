#!/usr/bin/env python3
"""Plot training reward and held-out pass@1 from the run logs.
    python rlvr/plot.py results/ results/figures/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path):
    return [json.loads(line) for line in open(path)]


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    runs = sorted(src.glob("grpo_s*/log.jsonl"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for path in runs:
        recs = load(path)
        seed = path.parent.name.split("_s")[-1]
        tr = [r for r in recs if r["type"] == "train"]
        xs = [r["step"] for r in tr]
        ys = [r["reward"] for r in tr]
        k = 10
        sm = [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]
        axes[0].plot(xs, sm, label=f"seed {seed}")
        for ax, split in ((axes[1], "id_test"), (axes[2], "ood_test")):
            ev = [r for r in recs if r["type"] == "eval" and r["split"] == split and r["mode"] == "greedy"]
            ax.plot([r["step"] for r in ev], [100 * r["pass1"] for r in ev], marker="o", label=f"seed {seed}")
    for name, style, label in (("rft_s1", ":", "RFT, 1,248 samples"), ("rft96_s1", "-.", "RFT, 7,488 samples"),
                               ("dpo_s1", "--", "DPO, 1,248 samples")):  # offline baselines: final greedy pass@1
        path = src / name / "log.jsonl"
        if path.exists():
            ev = [r for r in load(path) if r["type"] == "eval" and r["mode"] == "greedy"]
            for ax, split in ((axes[1], "id_test"), (axes[2], "ood_test")):
                v = [100 * r["pass1"] for r in ev if r["split"] == split]
                if v:
                    ax.axhline(v[-1], color="grey", linestyle=style, label=label)
    axes[0].set(title="Training reward (10-step mean)", xlabel="step", ylabel="pass rate of samples", ylim=(0, 1))
    axes[1].set(title="Held-out variants (32 tasks)", xlabel="GRPO step", ylabel="greedy pass@1 (%)", ylim=(0, 100))
    axes[2].set(title="Held-out families (41 tasks)", xlabel="GRPO step", ylabel="greedy pass@1 (%)", ylim=(0, 100))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dst / "grpo_curves.png", dpi=150)
    print("wrote", dst / "grpo_curves.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
