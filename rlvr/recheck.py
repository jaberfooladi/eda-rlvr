#!/usr/bin/env python3
"""Re-verify saved completions with a fresh set of test vectors.

Training and evaluation use one fixed vector set per task. A design that passes
only by matching those vectors would fail here. Prints, per file, how many
passing completions still pass with vectors drawn from another seed.
    python rlvr/recheck.py results/grpo_s1/samples_step120_ood_test_greedy.jsonl ...
"""
import json
import sys

from tasks import SUITE
from verify import check


def main(paths, seed=7):
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        passed = [r for r in rows if r["stage"] == "pass"]
        again = sum(check(SUITE[r["tid"]], r["text"], seed=seed)["pass"] for r in passed)
        print(f"{path}: {again} of {len(passed)} passing completions pass again with vector seed {seed}")


if __name__ == "__main__":
    main(sys.argv[1:])
