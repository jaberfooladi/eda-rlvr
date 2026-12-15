#!/usr/bin/env python3
"""How much of a model's failure is Icarus Verilog's strictness about redeclared ports?

With an ANSI-style header (`output p` in the port list), declaring `reg p;` again in the module body is
illegal under the Verilog standard. Icarus Verilog rejects it; some other tools accept it. This script moves
each such body declaration into the header (`output reg p`), verifies the completion again and prints pass@1
with and without the change.
    python rlvr/lenient_ports.py results/grpo_s1/samples_step0_id_test_greedy.jsonl ...
"""
import json
import re
import sys

from tasks import SUITE
from verify import check


def move_reg_into_header(text, name):
    body = re.search(r"^\s*reg\s*(\[[^\]]*\])?\s*" + name + r"\s*;\s*$", text, re.M)
    if not body:
        return None
    width = body.group(1) or ""
    text = text[:body.start()] + text[body.end():]
    port = re.search(r"\boutput\s*(wire\s*)?(\[[^\]]*\])?\s*" + name + r"\b", text)
    if not port:
        return None
    return text[:port.start()] + f"output reg {port.group(2) or width} {name}" + text[port.end():]


def lenient_pass(task, text, rounds=4):
    for _ in range(rounds):
        result = check(task, text)
        if result["stage"] != "compile":
            return result["pass"]
        found = re.search(r"'(\w+)' has already been declared", result.get("log", ""))
        if not found:
            return False
        text = move_reg_into_header(text, found.group(1))
        if text is None:
            return False
    return check(task, text)["pass"]


def main(paths):
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        strict = sum(r["stage"] == "pass" for r in rows)
        lenient = sum(lenient_pass(SUITE[r["tid"]], r["text"]) for r in rows)
        n = len(rows)
        print(f"{path}: strict {strict}/{n} ({100 * strict / n:.1f}%), "
              f"lenient {lenient}/{n} ({100 * lenient / n:.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
