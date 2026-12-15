"""Procedurally generated Verilog design tasks with Python reference models.

Every task has a natural-language specification, a port list, a Python reference
model and a golden Verilog implementation. The golden designs are used only to
check that each testbench accepts a correct design; the policy never sees them.

Tasks come in families (adders, encoders, counters, sequence detectors, ...).
Six families are held out completely and form the out-of-distribution test set;
one third of the parameter variants of every other family form the
in-distribution test set.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional


def nbits(n: int) -> int:
    """Bits needed to hold the values 0 .. n-1 (at least one)."""
    return max(1, math.ceil(math.log2(n)))


def mask(w: int) -> int:
    return (1 << w) - 1


@dataclass
class Port:
    name: str
    width: int
    out: bool = False


@dataclass
class Task:
    tid: str
    family: str
    kind: str                                   # "comb" or "seq"
    spec: str
    ports: list
    golden_body: str
    regs: tuple = ()                            # golden outputs declared as reg
    comb_ref: Optional[Callable] = None         # inputs -> outputs
    seq_reset: Optional[Callable] = None        # () -> state
    seq_step: Optional[Callable] = None         # (state, inputs) -> state
    seq_out: Optional[Callable] = None          # state -> outputs
    in_max: dict = field(default_factory=dict)  # exclusive upper bound per input
    p_one: dict = field(default_factory=dict)   # P(1) for 1-bit inputs of seq tasks
    split: str = "train"

    @property
    def module(self) -> str:
        return self.family

    def inputs(self):
        return [p for p in self.ports if not p.out]

    def outputs(self):
        return [p for p in self.ports if p.out]


def _decl(direction: str, width: int, name: str, reg: bool = False) -> str:
    kind = f"{direction} reg" if reg else direction
    rng = f" [{width - 1}:0]" if width > 1 else ""
    return f"{kind}{rng} {name}"


def header(task: Task, regs=()) -> str:
    decls = ["input clk", "input rst"] if task.kind == "seq" else []
    decls += [_decl("output" if p.out else "input", p.width, p.name, p.name in regs) for p in task.ports]
    return f"module {task.module} (\n    " + ",\n    ".join(decls) + "\n);"


def golden(task: Task) -> str:
    return header(task, task.regs) + "\n" + task.golden_body.strip("\n") + "\nendmodule\n"


def prompt(task: Task) -> str:
    parts = [f"Implement the Verilog module `{task.module}`.", "", "Specification:", task.spec]
    if task.kind == "seq":
        parts += ["", "Timing: clk is the clock and rst is a synchronous, active-high reset. "
                      "All outputs are registers that change only on the rising edge of clk."]
    parts += ["", "Interface (keep these port names, directions and widths):", header(task), "",
              "Write synthesizable Verilog-2005. Do not use initial blocks, system tasks such as $display, "
              "or compiler directives. Reply with the complete module in one ```verilog code block."]
    return "\n".join(parts)


FAMILIES = []  # (name, kind, held_out, parameter grid, builder)


def family(name, kind, grid, held_out=False):
    def deco(fn):
        FAMILIES.append((name, kind, held_out, grid, fn))
        return fn
    return deco


# ----------------------------------------------------------------------------- combinational

@family("add_carry", "comb", [dict(W=w) for w in (3, 4, 5, 6, 8, 10, 12, 16)])
def _add_carry(W):
    def ref(v):
        s = v["a"] + v["b"] + v["cin"]
        return {"sum": s, "cout": s >> W}
    return dict(
        spec=(f"Unsigned adder with carry. a and b are {W}-bit unsigned numbers and cin is a 1-bit carry input. "
              f"sum is the low {W} bits of a + b + cin and cout is the carry out (bit {W} of that sum)."),
        ports=[Port("a", W), Port("b", W), Port("cin", 1), Port("sum", W, True), Port("cout", 1, True)],
        golden_body="  assign {cout, sum} = a + b + cin;",
        comb_ref=ref)


@family("abs_diff", "comb", [dict(W=w) for w in (3, 4, 5, 6, 8, 10, 12, 16)], held_out=True)
def _abs_diff(W):
    return dict(
        spec=f"Absolute difference. a and b are {W}-bit unsigned numbers; d is |a - b| as a {W}-bit unsigned number.",
        ports=[Port("a", W), Port("b", W), Port("d", W, True)],
        golden_body="  assign d = (a > b) ? a - b : b - a;",
        comb_ref=lambda v: {"d": abs(v["a"] - v["b"])})


@family("mux", "comb", [dict(N=n, W=w) for n in (2, 4, 8) for w in (1, 3, 8)])
def _mux(N, W):
    return dict(
        spec=(f"{N}-to-1 multiplexer for {W}-bit words. The input bus d holds {N} words side by side: word k is "
              f"d[k*{W} +: {W}], with word 0 in the least significant bits. y is word number sel."),
        ports=[Port("d", N * W), Port("sel", nbits(N)), Port("y", W, True)],
        golden_body=f"  assign y = d[sel*{W} +: {W}];",
        comb_ref=lambda v: {"y": v["d"] >> (v["sel"] * W)})


@family("decoder", "comb", [dict(N=n) for n in (2, 3, 4, 5)])
def _decoder(N):
    M = 1 << N
    return dict(
        spec=(f"{N}-to-{M} decoder with enable. When en is 1, y has exactly one bit set, bit number a. "
              f"When en is 0, y is all zeros."),
        ports=[Port("a", N), Port("en", 1), Port("y", M, True)],
        golden_body=f"  assign y = en ? ({M}'d1 << a) : {M}'d0;",
        comb_ref=lambda v: {"y": (1 << v["a"]) if v["en"] else 0})


@family("prio_enc", "comb", [dict(W=w) for w in (4, 5, 6, 8, 12, 16)])
def _prio_enc(W):
    return dict(
        spec=(f"Priority encoder. x is a {W}-bit input. valid is 1 when any bit of x is 1. idx is the index of the "
              f"most significant 1 bit of x (bit {W - 1} has the highest priority). When x is zero, idx and valid are 0."),
        ports=[Port("x", W), Port("idx", nbits(W), True), Port("valid", 1, True)],
        golden_body=(f"  integer k;\n  always @(*) begin\n    idx = 0;\n    for (k = 0; k < {W}; k = k + 1)\n"
                     f"      if (x[k]) idx = k;\n  end\n  assign valid = |x;"),
        regs=("idx",),
        comb_ref=lambda v: {"idx": max(v["x"].bit_length() - 1, 0), "valid": int(v["x"] != 0)})


@family("popcount", "comb", [dict(W=w) for w in (3, 4, 5, 7, 8, 12, 16)])
def _popcount(W):
    return dict(
        spec=f"Population count. c is the number of 1 bits in the {W}-bit input x.",
        ports=[Port("x", W), Port("c", nbits(W + 1), True)],
        golden_body=(f"  integer k;\n  always @(*) begin\n    c = 0;\n    for (k = 0; k < {W}; k = k + 1)\n"
                     f"      c = c + x[k];\n  end"),
        regs=("c",),
        comb_ref=lambda v: {"c": bin(v["x"]).count("1")})


@family("parity", "comb", [dict(W=w) for w in (3, 4, 5, 8, 9, 16)])
def _parity(W):
    return dict(
        spec=f"Parity. p is 1 when the {W}-bit input x has an odd number of 1 bits, and 0 otherwise.",
        ports=[Port("x", W), Port("p", 1, True)],
        golden_body="  assign p = ^x;",
        comb_ref=lambda v: {"p": bin(v["x"]).count("1") & 1})


@family("cmp", "comb", [dict(W=w, S=s) for w in (4, 6, 8, 16) for s in (0, 1)])
def _cmp(W, S):
    def val(x):
        return x - (1 << W) if S and x >> (W - 1) else x

    def ref(v):
        a, b = val(v["a"]), val(v["b"])
        return {"lt": int(a < b), "eq": int(a == b), "gt": int(a > b)}
    kind = "signed (two's complement)" if S else "unsigned"
    sa, sb = ("$signed(a)", "$signed(b)") if S else ("a", "b")
    return dict(
        spec=(f"Magnitude comparator for {W}-bit {kind} numbers a and b. lt is 1 when a < b, eq is 1 when a == b "
              f"and gt is 1 when a > b; exactly one of them is 1."),
        ports=[Port("a", W), Port("b", W), Port("lt", 1, True), Port("eq", 1, True), Port("gt", 1, True)],
        golden_body=f"  assign lt = {sa} < {sb};\n  assign eq = a == b;\n  assign gt = {sa} > {sb};",
        comb_ref=ref)


@family("rotl", "comb", [dict(W=w) for w in (4, 5, 6, 8, 12, 16)])
def _rotl(W):
    return dict(
        spec=(f"Rotate left. y is the {W}-bit input x rotated left by s bit positions: bits leaving the most "
              f"significant end re-enter at the least significant end. s is between 0 and {W - 1}."),
        ports=[Port("x", W), Port("s", nbits(W)), Port("y", W, True)],
        golden_body=f"  assign y = (x << s) | (x >> ({W} - s));",
        comb_ref=lambda v: {"y": (v["x"] << v["s"]) | (v["x"] >> (W - v["s"]))},
        in_max={"s": W})


@family("bin2gray", "comb", [dict(W=w) for w in (3, 4, 5, 6, 8, 12, 16)])
def _bin2gray(W):
    return dict(
        spec=(f"Binary to Gray code converter. g is the {W}-bit reflected binary Gray code of the unsigned input b, "
              f"so that consecutive values of b give codes that differ in exactly one bit."),
        ports=[Port("b", W), Port("g", W, True)],
        golden_body="  assign g = b ^ (b >> 1);",
        comb_ref=lambda v: {"g": v["b"] ^ (v["b"] >> 1)})


@family("gray2bin", "comb", [dict(W=w) for w in (3, 4, 5, 6, 8, 12, 16)], held_out=True)
def _gray2bin(W):
    def ref(v):
        g, b = v["g"], 0
        while g:
            b ^= g
            g >>= 1
        return {"b": b}
    return dict(
        spec=(f"Gray code to binary converter. g is a {W}-bit reflected binary Gray code and b is the unsigned "
              f"binary number it encodes (the inverse of b ^ (b >> 1))."),
        ports=[Port("g", W), Port("b", W, True)],
        golden_body=(f"  integer k;\n  always @(*) begin\n    b[{W - 1}] = g[{W - 1}];\n"
                     f"    for (k = {W - 2}; k >= 0; k = k - 1)\n      b[k] = b[k + 1] ^ g[k];\n  end"),
        regs=("b",),
        comb_ref=ref)


@family("max3", "comb", [dict(W=w) for w in (3, 4, 6, 8, 12, 16)])
def _max3(W):
    return dict(
        spec=f"Maximum of three. a, b and c are {W}-bit unsigned numbers and m is the largest of them.",
        ports=[Port("a", W), Port("b", W), Port("c", W), Port("m", W, True)],
        golden_body=f"  wire [{W - 1}:0] ab = (a > b) ? a : b;\n  assign m = (ab > c) ? ab : c;",
        comb_ref=lambda v: {"m": max(v["a"], v["b"], v["c"])})


@family("sat_add", "comb", [dict(W=w) for w in (3, 4, 5, 6, 8, 10, 12, 16)], held_out=True)
def _sat_add(W):
    return dict(
        spec=(f"Saturating adder. a and b are {W}-bit unsigned numbers. y is a + b when the sum fits in {W} bits "
              f"and {mask(W)} (all ones) when it overflows."),
        ports=[Port("a", W), Port("b", W), Port("y", W, True)],
        golden_body=f"  wire [{W}:0] s = a + b;\n  assign y = s[{W}] ? {{{W}{{1'b1}}}} : s[{W - 1}:0];",
        comb_ref=lambda v: {"y": min(v["a"] + v["b"], mask(W))})


@family("clz", "comb", [dict(W=w) for w in (4, 5, 6, 8, 12, 16)], held_out=True)
def _clz(W):
    return dict(
        spec=(f"Count leading zeros. n is the number of consecutive 0 bits at the most significant end of the "
              f"{W}-bit input x; n is {W} when x is zero."),
        ports=[Port("x", W), Port("n", nbits(W + 1), True)],
        golden_body=(f"  integer k;\n  reg done;\n  always @(*) begin\n    n = 0;\n    done = 0;\n"
                     f"    for (k = {W - 1}; k >= 0; k = k - 1) begin\n"
                     f"      if (x[k]) done = 1;\n      else if (!done) n = n + 1;\n    end\n  end"),
        regs=("n",),
        comb_ref=lambda v: {"n": W - v["x"].bit_length()})


@family("alu", "comb", [dict(W=w) for w in (4, 6, 8, 12, 16)])
def _alu(W):
    ops = [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a & b, lambda a, b: a | b,
           lambda a, b: a ^ b, lambda a, b: a << 1, lambda a, b: a >> 1, lambda a, b: int(a < b)]
    return dict(
        spec=(f"{W}-bit ALU on unsigned operands a and b. op selects the result y: 0: a + b, 1: a - b, "
              f"2: a AND b, 3: a OR b, 4: a XOR b, 5: a shifted left by one bit, 6: a shifted right by one bit "
              f"(logical), 7: 1 when a < b and 0 otherwise. Results wrap modulo 2^{W}."),
        ports=[Port("a", W), Port("b", W), Port("op", 3), Port("y", W, True)],
        golden_body=("  always @(*) begin\n    case (op)\n      3'd0: y = a + b;\n      3'd1: y = a - b;\n"
                     "      3'd2: y = a & b;\n      3'd3: y = a | b;\n      3'd4: y = a ^ b;\n"
                     "      3'd5: y = a << 1;\n      3'd6: y = a >> 1;\n      default: y = (a < b) ? 1 : 0;\n"
                     "    endcase\n  end"),
        regs=("y",),
        comb_ref=lambda v: {"y": ops[v["op"]](v["a"], v["b"])})


# ----------------------------------------------------------------------------- sequential

@family("counter_mod", "seq", [dict(N=n) for n in (3, 5, 6, 7, 10, 12)])
def _counter_mod(N):
    return dict(
        spec=(f"Modulo-{N} counter with enable. q counts 0, 1, ..., {N - 1}, 0, ... and advances by one on each "
              f"rising edge of clk when en is 1; when en is 0, q holds its value. Reset sets q to 0."),
        ports=[Port("en", 1), Port("q", nbits(N), True)],
        golden_body=(f"  always @(posedge clk) begin\n    if (rst) q <= 0;\n"
                     f"    else if (en) q <= (q == {N - 1}) ? 0 : q + 1;\n  end"),
        regs=("q",),
        seq_reset=lambda: 0,
        seq_step=lambda s, v: (0 if s == N - 1 else s + 1) if v["en"] else s,
        seq_out=lambda s: {"q": s},
        p_one={"en": 0.8})


@family("updown", "seq", [dict(W=w) for w in (3, 4, 5, 8, 12)])
def _updown(W):
    return dict(
        spec=(f"{W}-bit up/down counter. On each rising edge of clk with en = 1, q increases by one when up is 1 "
              f"and decreases by one when up is 0, wrapping around modulo 2^{W}. When en is 0, q holds. "
              f"Reset sets q to 0."),
        ports=[Port("en", 1), Port("up", 1), Port("q", W, True)],
        golden_body=("  always @(posedge clk) begin\n    if (rst) q <= 0;\n"
                     "    else if (en) q <= up ? q + 1 : q - 1;\n  end"),
        regs=("q",),
        seq_reset=lambda: 0,
        seq_step=lambda s, v: (((s + 1) if v["up"] else (s - 1)) & mask(W)) if v["en"] else s,
        seq_out=lambda s: {"q": s},
        p_one={"en": 0.8})


@family("shift_reg", "seq", [dict(W=w) for w in (3, 4, 5, 8, 12, 16)])
def _shift_reg(W):
    return dict(
        spec=(f"{W}-bit serial-in, parallel-out shift register. On each rising edge of clk with en = 1, q shifts "
              f"left by one bit and din enters at bit 0, so q becomes {{q[{W - 2}:0], din}}. When en is 0, q holds. "
              f"Reset sets q to 0."),
        ports=[Port("en", 1), Port("din", 1), Port("q", W, True)],
        golden_body=(f"  always @(posedge clk) begin\n    if (rst) q <= 0;\n"
                     f"    else if (en) q <= {{q[{W - 2}:0], din}};\n  end"),
        regs=("q",),
        seq_reset=lambda: 0,
        seq_step=lambda s, v: (((s << 1) | v["din"]) & mask(W)) if v["en"] else s,
        seq_out=lambda s: {"q": s},
        p_one={"en": 0.8})


@family("edge_detect", "seq", [dict(M=m) for m in ("rising", "falling", "any")])
def _edge_detect(M):
    words, expr = {"rising": ("din is 1 and prev is 0", "din & ~prev"),
                   "falling": ("din is 0 and prev is 1", "~din & prev"),
                   "any": ("din differs from prev", "din ^ prev")}[M]
    f = {"rising": lambda d, p: d & (1 - p), "falling": lambda d, p: (1 - d) & p, "any": lambda d, p: d ^ p}[M]
    return dict(
        spec=(f"{M.capitalize()}-edge detector. A register prev holds the value of din seen at the previous clock "
              f"edge. On each rising edge of clk, pulse becomes 1 when {words}, and 0 otherwise; at the same "
              f"edge prev takes the value of din. Reset sets prev and pulse to 0."),
        ports=[Port("din", 1), Port("pulse", 1, True)],
        golden_body=("  reg prev;\n  always @(posedge clk) begin\n    if (rst) begin prev <= 0; pulse <= 0; end\n"
                     f"    else begin pulse <= {expr}; prev <= din; end\n  end"),
        regs=("pulse",),
        seq_reset=lambda: (0, 0),
        seq_step=lambda s, v: (v["din"], f(v["din"], s[0])),
        seq_out=lambda s: {"pulse": s[1]})


LFSR_TAPS = {4: (3, 2), 5: (4, 2), 6: (5, 4), 7: (6, 5), 8: (7, 5, 4, 3), 16: (15, 14, 12, 3)}


@family("lfsr", "seq", [dict(W=w) for w in (4, 5, 6, 7, 8, 16)])
def _lfsr(W):
    taps = LFSR_TAPS[W]
    seed = 0xACE1 & mask(W) if W >= 8 else 1
    fb = " ^ ".join(f"q[{t}]" for t in taps)

    def step(s, v):
        bit = 0
        for t in taps:
            bit ^= (s >> t) & 1
        return ((s << 1) | bit) & mask(W)
    return dict(
        spec=(f"{W}-bit linear feedback shift register. Reset loads q with {W}'h{seed:x}. Otherwise, on each rising "
              f"edge of clk, q shifts left by one bit and the new bit 0 is fb = {fb}, computed from the old q, "
              f"so q becomes {{q[{W - 2}:0], fb}}."),
        ports=[Port("q", W, True)],
        golden_body=(f"  wire fb = {fb};\n  always @(posedge clk) begin\n    if (rst) q <= {W}'h{seed:x};\n"
                     f"    else q <= {{q[{W - 2}:0], fb}};\n  end"),
        regs=("q",),
        seq_reset=lambda: seed,
        seq_step=step,
        seq_out=lambda s: {"q": s})


@family("accum", "seq", [dict(W=w) for w in (4, 6, 8, 12, 16)])
def _accum(W):
    return dict(
        spec=(f"{W}-bit accumulator. On each rising edge of clk: if clr is 1, acc becomes 0; otherwise, if en is 1, "
              f"acc becomes acc + din (modulo 2^{W}); otherwise acc holds. Reset sets acc to 0."),
        ports=[Port("en", 1), Port("clr", 1), Port("din", W), Port("acc", W, True)],
        golden_body=("  always @(posedge clk) begin\n    if (rst || clr) acc <= 0;\n"
                     "    else if (en) acc <= acc + din;\n  end"),
        regs=("acc",),
        seq_reset=lambda: 0,
        seq_step=lambda s, v: 0 if v["clr"] else (((s + v["din"]) & mask(W)) if v["en"] else s),
        seq_out=lambda s: {"acc": s},
        p_one={"en": 0.8, "clr": 0.1})


@family("seq_detect", "seq", [dict(P=p) for p in ("101", "110", "1011", "1001", "0110", "11010", "10011")])
def _seq_detect(P):
    L, H, val = len(P), len(P) - 1, int(P, 2)

    def step(s, v):
        word = (s[0] << 1) | v["din"]
        return (word & mask(H), int(word == val))
    return dict(
        spec=(f"Overlapping sequence detector for the bit pattern {P} (oldest bit first). A history register h "
              f"holds the previous {H} values of din, newest in bit 0. On each rising edge of clk, det becomes 1 "
              f"when the {L} bits {{h, din}} equal {L}'b{P}, and 0 otherwise; at the same edge din is shifted "
              f"into h. Reset sets h and det to 0."),
        ports=[Port("din", 1), Port("det", 1, True)],
        golden_body=(f"  reg [{H - 1}:0] h;\n  always @(posedge clk) begin\n"
                     f"    if (rst) begin h <= 0; det <= 0; end\n"
                     f"    else begin det <= ({{h, din}} == {L}'b{P}); h <= {{h[{H - 2}:0], din}}; end\n  end"),
        regs=("det",),
        seq_reset=lambda: (0, 0),
        seq_step=step,
        seq_out=lambda s: {"det": s[1]})


@family("pulse_every", "seq", [dict(N=n) for n in (2, 3, 4, 5, 7, 9)], held_out=True)
def _pulse_every(N):
    return dict(
        spec=(f"Periodic pulse generator. An internal counter c counts clock edges. On each rising edge of clk: "
              f"if c equals {N - 1}, c returns to 0 and p becomes 1; otherwise c increases by one and p becomes 0. "
              f"Reset sets c and p to 0, so p is 1 for one cycle in every {N}."),
        ports=[Port("p", 1, True)],
        golden_body=(f"  reg [{nbits(N) - 1}:0] c;\n  always @(posedge clk) begin\n"
                     f"    if (rst) begin c <= 0; p <= 0; end\n"
                     f"    else if (c == {N - 1}) begin c <= 0; p <= 1; end\n"
                     f"    else begin c <= c + 1; p <= 0; end\n  end"),
        regs=("p",),
        seq_reset=lambda: (0, 0),
        seq_step=lambda s, v: (0, 1) if s[0] == N - 1 else (s[0] + 1, 0),
        seq_out=lambda s: {"p": s[1]})


@family("run_max", "seq", [dict(W=w) for w in (3, 4, 6, 8, 12, 16)], held_out=True)
def _run_max(W):
    return dict(
        spec=(f"Running maximum. m is a {W}-bit register. On each rising edge of clk, m becomes the larger of m "
              f"and the unsigned input din. Reset sets m to 0."),
        ports=[Port("din", W), Port("m", W, True)],
        golden_body="  always @(posedge clk) begin\n    if (rst) m <= 0;\n    else if (din > m) m <= din;\n  end",
        regs=("m",),
        seq_reset=lambda: 0,
        seq_step=lambda s, v: max(s, v["din"]),
        seq_out=lambda s: {"m": s})


# ----------------------------------------------------------------------------- suite, stimuli, reference outputs

def build_suite() -> list:
    tasks = []
    for name, kind, held_out, grid, fn in FAMILIES:
        for params in grid:
            tid = name + "_" + "_".join(f"{k}{v}" for k, v in params.items())
            t = Task(tid=tid, family=name, kind=kind, **fn(**params))
            t.split = "ood_test" if held_out else "train"
            tasks.append(t)
    by_family = {}
    for t in tasks:
        if t.split == "train":
            by_family.setdefault(t.family, []).append(t)
    for ts in by_family.values():  # one third of each training family's variants is held out
        ts.sort(key=lambda t: hashlib.sha256(t.tid.encode()).hexdigest())
        for t in ts[:max(1, len(ts) // 3)]:
            t.split = "id_test"
    return tasks


SUITE = {t.tid: t for t in build_suite()}


def split(name: str) -> list:
    return [t for t in SUITE.values() if t.split == name]


def vectors(task: Task, seed: int = 0, n_random: int = 150, cycles: int = 64) -> list:
    rng = random.Random(f"{task.tid}:{seed}")
    ins = task.inputs()
    hi = {p.name: task.in_max.get(p.name, 1 << p.width) for p in ins}

    def draw(p):  # half uniform, half log-uniform so that small magnitudes are covered too
        if rng.random() < 0.5:
            return rng.randrange(hi[p.name])
        return rng.randrange(min(hi[p.name], 1 << rng.randint(0, p.width)))

    if task.kind == "comb":
        if sum(p.width for p in ins) <= 8:
            names = [p.name for p in ins]
            return [dict(zip(names, c)) for c in itertools.product(*[range(hi[n]) for n in names])]
        vecs = [{p.name: 0 for p in ins}, {p.name: hi[p.name] - 1 for p in ins}]
        return vecs + [{p.name: draw(p) for p in ins} for _ in range(n_random)]
    vecs = []
    for t in range(cycles):
        v = {"rst": int(t == 0 or rng.random() < 0.03)}
        for p in ins:
            v[p.name] = int(rng.random() < task.p_one.get(p.name, 0.5)) if p.width == 1 else draw(p)
        vecs.append(v)
    return vecs


def expected(task: Task, vecs: list) -> list:
    if task.kind == "comb":
        raw = [task.comb_ref(v) for v in vecs]
    else:
        s, raw = None, []
        for v in vecs:
            s = task.seq_reset() if v["rst"] else task.seq_step(s, v)
            raw.append(task.seq_out(s))
    return [[r[p.name] & mask(p.width) for p in task.outputs()] for r in raw]


def testbench(task: Task, vecs: list, nonce: str) -> str:
    ins, outs = task.inputs(), task.outputs()
    lines = [f"module tb_{nonce};"]
    if task.kind == "seq":
        lines += ["  reg clk = 1'b0;", "  reg rst = 1'b1;"]
    lines += [f"  reg [{p.width - 1}:0] {p.name};" for p in ins]
    lines += [f"  wire [{p.width - 1}:0] {p.name};" for p in outs]
    conns = ([".clk(clk)", ".rst(rst)"] if task.kind == "seq" else []) + [f".{p.name}({p.name})" for p in task.ports]
    lines.append(f"  {task.module} dut ({', '.join(conns)});")
    show = f'$display("{nonce} {" ".join(["%h"] * len(outs))}", {", ".join(p.name for p in outs)});'
    lines.append("  initial begin")
    for v in vecs:
        drive = " ".join(f"{p.name} = {p.width}'d{v[p.name]};" for p in ins)
        if task.kind == "seq":
            lines.append(f"    rst = 1'b{v['rst']}; {drive} #1 clk = 1'b1; #1 {show} clk = 1'b0;")
        else:
            lines.append(f"    {drive} #1 {show}")
    lines += ["    $finish;", "  end", "endmodule"]
    return "\n".join(lines) + "\n"
