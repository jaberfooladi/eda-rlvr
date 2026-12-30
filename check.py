#!/usr/bin/env python3
"""Runs the saved answers of the models through the simulator again and compares the counts with the first table of README.md.

    python3 check.py        needs Python 3.9 or newer and Icarus Verilog, no GPU and no model, and takes about a minute

results/ holds one answer per task (greedy decoding) of every model for the two test sets: 32 new versions of the 18 kinds of task
used in training, and 41 tasks of six kinds that training never used.
"""
import json
import os
import shutil
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "rlvr"))
from verify import IVERILOG, score_many  # noqa: E402

SETS = ["id_test", "ood_test"]
RUNS = [  # name, folder in results/, name of the sample files
    ("before training", "grpo_s1", "step0"),
    ("GRPO, seed 1", "grpo_s1", "step120"),
    ("GRPO, seed 2", "grpo_s2", "step120"),
    ("GRPO, seed 3", "grpo_s3", "step120"),
    ("DPO", "dpo_s1", "final"),
    ("rejection sampling, one round", "rft_s1", "final"),
    ("rejection sampling, 96 per prompt", "rft96_s1", "final"),
]


def main():
    if not shutil.which(IVERILOG):
        sys.exit("Icarus Verilog (iverilog) is missing: https://github.com/steveicarus/iverilog")
    summary = json.load(open(os.path.join(HERE, "results", "summary.json")))
    share = {s: [] for s in SETS}
    answers = wrong = 0
    print(f"{'solved by':36}{'new versions':>16}{'new kinds of task':>22}")
    for name, run, step in RUNS:
        cells, same = [], True
        for s in SETS:
            path = os.path.join(HERE, "results", run, f"samples_{step}_{s}_greedy.jsonl")
            rows = [json.loads(line) for line in open(path)]
            solved = sum(r["pass"] for r in score_many([(r["tid"], r["text"]) for r in rows], workers=os.cpu_count() or 2))
            stated = summary["base"] if step == "step0" else summary["runs"][run]
            same &= abs(solved / len(rows) - stated[f"{s}/greedy"]) < 1e-9
            answers += len(rows)
            if run.startswith("grpo") and step != "step0":
                share[s].append(100 * solved / len(rows))
            cells.append(f"{solved} of {len(rows)}")
        wrong += not same
        print(f"{name:36}{cells[0]:>16}{cells[1]:>22}   {'as stated' if same else 'NOT AS STATED'}", flush=True)
    mean = [f"{statistics.mean(share[s]):.1f} %" for s in SETS]
    print(f"{'GRPO, mean of the three seeds':36}{mean[0]:>16}{mean[1]:>22}")
    print(f"\n{answers} answers simulated, {wrong} of {len(RUNS)} rows differ from README.md")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
