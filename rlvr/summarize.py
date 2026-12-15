#!/usr/bin/env python3
"""Collect the evaluations of all runs into one table.
    python rlvr/summarize.py results/
"""
import json
import statistics
import sys
from pathlib import Path

MODES = [("id_test", "greedy"), ("ood_test", "greedy"), ("id_test", "sampled_T0.7_n4"), ("ood_test", "sampled_T0.7_n4")]


def evals(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["type"] == "eval":
            out[(r["step"], r["split"], r["mode"])] = r
    return out


def main(root):
    root = Path(root)
    rows, base = [], None
    for run in sorted(root.glob("*/log.jsonl")):
        name = run.parent.name
        ev = evals(run)
        last = max(s for s, _, _ in ev)
        if name.startswith("grpo") and base is None:
            base = {k: ev[(0, *k)]["pass1"] for k in MODES}
        rows.append((name, {k: ev[(last, *k)]["pass1"] for k in MODES if (last, *k) in ev},
                     ev.get((last, "ood_test", "greedy"), {}).get("stages"), last))
    lines = ["| run | ID greedy | OOD greedy | ID sampled | OOD sampled |", "|---|---|---|---|---|"]
    fmt = lambda d: " | ".join(f"{100 * d[k]:.1f}" if k in d else "-" for k in MODES)
    lines.append(f"| base model | {fmt(base)} |")
    for name, d, _, last in rows:
        lines.append(f"| {name} (step {last}) | {fmt(d)} |")
    grpo = [d for n, d, _, _ in rows if n.startswith("grpo")]
    if len(grpo) > 1:
        agg = {k: statistics.mean(d[k] for d in grpo) for k in MODES if all(k in d for d in grpo)}
        sd = {k: statistics.pstdev(d[k] for d in grpo) for k in agg}
        lines.append("| GRPO mean (sd) over %d seeds | %s |" % (len(grpo), " | ".join(
            f"{100 * agg[k]:.1f} ({100 * sd[k]:.1f})" if k in agg else "-" for k in MODES)))
    table = "\n".join(lines)
    print(table)
    (root / "summary.md").write_text(table + "\n")
    json.dump({"base": {"/".join(k): v for k, v in base.items()},
               "runs": {n: {"step": last, **{"/".join(k): v for k, v in d.items()}, "ood_greedy_stages": st}
                        for n, d, st, last in rows}},
              open(root / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
