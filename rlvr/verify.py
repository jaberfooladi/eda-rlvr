"""Verifier: compile and simulate a completion against the task's testbench.

The reward is binary: 1 when the design compiles with Icarus Verilog and every
sampled output matches the Python reference model, 0 otherwise. Expected values
never enter the simulation; the testbench only prints the design's outputs,
tagged with a random nonce, and the comparison happens in Python. Constructs
that could print, stop the simulation or read files are rejected before
compilation, so a design cannot report its own success.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from tasks import SUITE, Task, expected, testbench, vectors

IVERILOG = os.environ.get("IVERILOG", "iverilog")
VVP = os.environ.get("VVP", "vvp")
FENCE = re.compile(r"```[ \t]*([A-Za-z]*)[ \t]*\n(.*?)```", re.S)
BANNED = [
    (re.compile(r"\$(?!signed\b|unsigned\b|clog2\b)[A-Za-z_]\w*"), "system task"),
    (re.compile(r"`"), "compiler directive"),
    (re.compile(r"\binitial\b"), "initial block"),
    (re.compile(r"\b(force|release|deassign|fork|join)\b"), "simulation-only construct"),
]


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def extract(text: str, module: str):
    """Return the code block that defines `module`, else the first block, else None."""
    blocks = [b for _, b in FENCE.findall(text)]
    for b in blocks:
        if re.search(rf"\bmodule\s+{re.escape(module)}\b", b):
            return b
    return blocks[0] if blocks else None


def check(task: Task, completion: str, seed: int = 0, timeout: float = 10.0) -> dict:
    code = extract(completion, task.module)
    if code is None:
        return {"stage": "format", "pass": False}
    code = strip_comments(code)
    for rx, why in BANNED:
        if rx.search(code):
            return {"stage": "banned", "why": why, "pass": False}
    vecs = vectors(task, seed)
    exp = expected(task, vecs)
    nonce = "R" + secrets.token_hex(6)
    tmp = tempfile.mkdtemp(prefix="rlvr_")
    try:
        with open(os.path.join(tmp, "dut.v"), "w") as f:
            f.write(code)
        with open(os.path.join(tmp, "tb.v"), "w") as f:
            f.write(testbench(task, vecs, nonce))
        r = subprocess.run([IVERILOG, "-g2012", "-o", "sim.vvp", "tb.v", "dut.v"], cwd=tmp,
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return {"stage": "compile", "pass": False, "log": r.stderr[-400:]}
        r = subprocess.run([VVP, "-n", "sim.vvp"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        rows = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith(nonce + " ")]
        if len(rows) != len(exp):
            return {"stage": "runtime", "pass": False, "rows": len(rows), "want": len(exp)}
        good = 0
        for got, want in zip(rows, exp):
            try:
                vals = [int(x, 16) for x in got]
            except ValueError:  # x or z in an output
                continue
            good += vals == want
        ok = good == len(exp)
        return {"stage": "pass" if ok else "mismatch", "pass": ok, "frac": good / len(exp)}
    except subprocess.TimeoutExpired:
        return {"stage": "timeout", "pass": False}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def score_many(items, workers: int = 12) -> list:
    """items: iterable of (task id, completion text). Returns one result dict per item."""
    items = list(items)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda it: check(SUITE[it[0]], it[1]), items))
