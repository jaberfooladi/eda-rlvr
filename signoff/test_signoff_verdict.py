#!/usr/bin/env python3
"""Tests of signoff/signoff_verdict.py: a sign-off directory with every check passing gives VERDICT PASS; each single defect gives VERDICT
FAIL naming exactly the check that must fail: LVS MISMATCH, port difference, incomplete or non-zero DRC report,
another GDS hash, setup or hold failing at the declared period (also when a longer period passes), no declared
period, a failing or missing netlist test, a failed repair, a flattened copy without its count check or its XOR,
and each corner check (slow setup and hold, fast setup at the declared period and fast hold, the SPEF read).
    python3 signoff/test_signoff_verdict.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
H = "a" * 64
H2 = "b" * 64
HF = "d" * 64  # the flattened copy
REPORT = '<?xml version="1.0"?>\n<report-database>\n <items>\n </items>\n</report-database>\n'
SPEF = "parasitics: /work/runs/chip/v/signoff/rcx/fill.spef\n"


def good(root):
    R = os.path.join(root, "v", "signoff")
    os.makedirs(os.path.join(R, "drc"))
    os.makedirs(os.path.join(R, "lvs", "lvs"))
    os.makedirs(os.path.join(R, "rcx"))
    w = lambda p, t: open(os.path.join(R, p), "w").write(t)
    open(os.path.join(root, "v", "status.txt"), "w").write("OK clean after 2 rounds\n")
    w("final_gds.sha256", f"{H}  runs/chip/signoff/chip_final.gds\n")
    w("declared_period.txt", "11 declared\n")
    w("drc/gds.sha256", f"{H}  runs/chip/signoff/chip_final.gds\n")
    for deck in ("minimal", "maximal"):
        w(f"drc/drc_{deck}.rc", "0 0 3600\n")
        w(f"drc/drc_{deck}.json", json.dumps({"markers": 0, "categories": {}}))
        w(f"drc/drc_{deck}.lyrdb", REPORT)
    w("lvs/lvs/result.txt", "verdict MATCH (klayout exit 0, 100 s, mode deep, black boxes RM_IHPSG13_1P_*, "
      "fill excluded from the connectivity)\nlvs_port_check: 209 schematic ports, 209 layout ports, 0 missing in layout, "
      f"0 extra in layout\n{H}  runs/chip/signoff/chip_final.gds\n{'c' * 64}  runs/chip/v/signoff/lvs/chip.cdl\n")
    w("rcx/gds.sha256", f"{H}  runs/chip/signoff/chip_final.gds\n")
    w("rcx/sta_fmax.log", SPEF + "STA period 10 ns\nworst slack max -0.300\ntns max -5.0\nworst slack min 0.010\n"
      "STA period 11 ns\nworst slack max 0.400\ntns max 0.000\nworst slack min 0.010\n")
    w("rcx/hold_endpoints.log", SPEF + "HOLD violating endpoints 0 (SRAM macro pins 0), total negative slack 0.000 ns\n")
    rec = lambda sim, t: {"test": t, "sim": sim, "fuse": "none", "ok": True, "mism": 0, "err": 0, "errors": None,
                          "netlist_pass": 1, "rtl_pass": 1, "netlist_cycles": 1000, "rtl_cycles": 1000, "checked": 10}
    w("nt_verilator.json", json.dumps({"netlist": "6_final.v", "results": [rec("verilator", f"p{i}") for i in range(39)]}))
    w("nt_icarus.json", json.dumps({"netlist": "6_final.v", "results": [rec("icarus", f"p{i}") for i in range(3)]}))
    return R


def edit(R, path, fn):
    p = os.path.join(R, path)
    text = open(p).read()
    new = fn(text)
    assert new != text, f"mutation of {path} changed nothing"
    open(p, "w").write(new)


def flat(R, src=H, counted=True, xor="0", xor_files=(H, HF)):
    """LVS run on a flattened copy HF of src, with or without the count check and the XOR record."""
    edit(R, "lvs/lvs/result.txt", lambda t: t.replace(H, HF))
    open(os.path.join(R, "lvs/flatten_pair.sha256"), "w").write(f"{src}  final.gds\n{HF}  lvs_flat.gds\n")
    open(os.path.join(R, "lvs/flatten.log"), "w").write(
        "gds_flatten_vias: geometry unchanged on all 44 layers; written lvs_flat.gds\n" if counted else "gds_flatten_vias: written\n")
    if xor is not None:
        os.makedirs(os.path.join(R, "lvs", "xor"), exist_ok=True)
        open(os.path.join(R, "lvs", "xor", "xor_result.txt"), "w").write(
            (f"XOR differences 0 (strmxor exit 0, top acc_top, 1200 s)\n" if xor == "0" else
             "XOR differences FOUND (strmxor exit 1, top acc_top, 1200 s; see xor.log)\n") +
            f"{xor_files[0]}  final.gds\n{xor_files[1]}  lvs_flat.gds\n")


def replacement(R, variant):
    flat(R)
    src = os.path.join(R, "lvs")
    new = os.path.join(R, "lvs3")
    os.rename(src, new)
    shutil.copytree(new, src)  # an old MATCH must not mask a failed selected run
    deck = "/work/runs/lvs/deck_fixed/sg13g2.lvs"
    pin = dict(directory="lvs3", gds_sha256=H, flat_sha256=HF, cdl_sha256="c" * 64, deck=deck)
    result = "lvs3/lvs/result.txt"
    edit(R, result, lambda s: s.replace("connectivity)", "connectivity, deck " + deck + ")"))
    if variant == "moved":
        os.rename(src, src + "_first")
        os.rename(new, src)
    elif variant == "wrong cdl":
        pin["cdl_sha256"] = H2
    elif variant == "wrong deck":
        pin["deck"] = "/another/deck"
    elif variant == "mismatch":
        edit(R, result, lambda s: s.replace("verdict MATCH", "verdict MISMATCH"))
    elif variant == "wrong copy":
        pin["flat_sha256"] = H2
    elif variant == "missing":
        rm(R, result)
    with open(os.path.join(R, "lvs_selection.json"), "w") as f:
        json.dump(pin, f)


def corners(R, slow=None, fsetup=None, fhold=None, spef=SPEF):
    """Corner logs as signoff/run_corners.sh writes them; the default passes at the declared period 11 ns."""
    os.makedirs(os.path.join(R, "corners"), exist_ok=True)
    if slow is None:
        slow = "".join(f"STA period {p} ns\nworst slack max {p - 11.453:.3f}\nworst slack min 0.120\n"
                       for p in range(11, 22))
    fsetup = fsetup if fsetup is not None else "STA period 11 ns\nworst slack max 2.100\nworst slack min 0.005\n"
    fhold = fhold if fhold is not None else "HOLD violating endpoints 0 (SRAM macro pins 0), total negative slack 0.000 ns\n"
    for f, t in (("slow_setup.log", slow), ("fast_setup.log", fsetup), ("fast_hold.log", fhold)):
        if t is not False:
            open(os.path.join(R, "corners", f), "w").write(spef + t)


def rm(R, p):
    os.remove(os.path.join(R, p))


TWELVE = "STA period 12 ns\nworst slack max 0.400\ntns max 0.000\nworst slack min 0.010\n"
REQ = ["--require-corners"]
# name: (mutation, extra arguments, expected exit, expected "VERDICT FAIL: ..." list or None)
CASES = {
    **{f"replacement {variant}": (lambda R, v=variant: replacement(R, v), [], rc, "lvs" if rc else None)
       for variant, rc in (("waiting for promotion", 0), ("moved", 0), ("wrong cdl", 1), ("wrong deck", 1),
                           ("mismatch", 1), ("wrong copy", 1), ("missing", 1))},
    "all good": (None, [], 0, None),
    "LVS MISMATCH": (lambda R: edit(R, "lvs/lvs/result.txt", lambda t: t.replace("verdict MATCH", "verdict MISMATCH")), [], 1, "lvs"),
    "LVS ports differ": (lambda R: edit(R, "lvs/lvs/result.txt", lambda t: t.replace("0 missing in layout", "1 missing in layout")), [], 1, "lvs"),
    "LVS on another GDS": (lambda R: edit(R, "lvs/lvs/result.txt", lambda t: t.replace(H, H2)), [], 1, "lvs"),
    "LVS missing": (lambda R: rm(R, "lvs/lvs/result.txt"), [], 1, "lvs"),
    "maximal deck incomplete": (lambda R: (edit(R, "drc/drc_maximal.lyrdb", lambda t: t.replace("</report-database>", "")),
                                           rm(R, "drc/drc_maximal.json")), [], 1, "drc_maximal"),
    "maximal deck report exit 1": (lambda R: edit(R, "drc/drc_maximal.rc", lambda t: "0 1 3600\n"), [], 1, "drc_maximal"),
    "minimal deck 3 markers": (lambda R: edit(R, "drc/drc_minimal.json", lambda t: json.dumps({"markers": 3})), [], 1, "drc_minimal"),
    "DRC on another GDS": (lambda R: edit(R, "drc/gds.sha256", lambda t: t.replace(H, H2)), [], 1, "drc_minimal, drc_maximal"),
    "setup fails everywhere": (lambda R: edit(R, "rcx/sta_fmax.log", lambda t: t.replace("worst slack max 0.400", "worst slack max -0.010")), [], 1, "timing"),
    "setup fails at the declared period, a longer one passes": (
        lambda R: edit(R, "rcx/sta_fmax.log", lambda t: t.replace("worst slack max 0.400", "worst slack max -0.010") + TWELVE), [], 1, "timing"),
    "declared period not among the periods run": (lambda R: edit(R, "declared_period.txt", lambda t: "13 declared\n"), [], 1, "timing"),
    "no declared period": (lambda R: rm(R, "declared_period.txt"), [], 1, "timing"),
    "--period at a failing period overrides the file": (None, ["--period", "10"], 1, "timing"),
    "--period at a passing period without the file": (lambda R: rm(R, "declared_period.txt"), ["--period", "11"], 0, None),
    "hold endpoints fail": (lambda R: edit(R, "rcx/hold_endpoints.log", lambda t: t.replace("endpoints 0", "endpoints 4")), [], 1, "timing"),
    "hold slack negative": (lambda R: edit(R, "rcx/sta_fmax.log", lambda t: t.replace("worst slack min 0.010", "worst slack min -0.020")), [], 1, "timing"),
    "timing on another GDS": (lambda R: edit(R, "rcx/gds.sha256", lambda t: t.replace(H, H2)), [], 1, "timing"),
    "netlist test mismatch": (lambda R: edit(R, "nt_verilator.json", lambda t: t.replace('"mism": 0', '"mism": 2', 1)), [], 1, "nt_verilator"),
    "netlist test missing": (lambda R: rm(R, "nt_icarus.json"), [], 1, "nt_icarus"),
    "netlist tests too few": (lambda R: edit(R, "nt_icarus.json", lambda t: json.dumps({"results": json.loads(t)["results"][:2]})), [], 1, "nt_icarus"),
    "repair not clean": (lambda R: open(os.path.join(os.path.dirname(R), "status.txt"), "w").write("FAILED: not clean after 4 rounds\n"), [], 1, "route"),
    # LVS on a flattened copy: accepted only with the count check, the XOR record with 0 differences, both naming H
    "LVS on a flattened copy, counts and XOR checked": (lambda R: flat(R), [], 0, None),
    "LVS on a flattened copy without any check": (lambda R: edit(R, "lvs/lvs/result.txt", lambda t: t.replace(H, HF)), [], 1, "lvs"),
    "LVS on a flattened copy of another GDS": (lambda R: flat(R, src=H2, xor_files=(H2, HF)), [], 1, "lvs"),
    "LVS on a flattened copy, counts not checked": (lambda R: flat(R, counted=False), [], 1, "lvs"),
    "LVS on a flattened copy, XOR missing": (lambda R: flat(R, xor=None), [], 1, "lvs"),
    "LVS on a flattened copy, XOR found differences": (lambda R: flat(R, xor="found"), [], 1, "lvs"),
    "LVS on a flattened copy, XOR of other files": (lambda R: flat(R, xor_files=(H, H2)), [], 1, "lvs"),
    # corners: informational by default, required with --require-corners
    "corners passing, required": (lambda R: corners(R), REQ, 0, None),
    "corners failing, not required": (lambda R: corners(R, fhold="HOLD violating endpoints 8 (SRAM macro pins 1), total negative slack -0.164 ns\n"), [], 0, None),
    "corners missing, required": (None, REQ, 1, "slow_grid, setup_slow, hold_slow, setup_fast, hold_fast, corners_spef"),
    "fast hold endpoints fail, required": (
        lambda R: corners(R, fhold="HOLD violating endpoints 8 (SRAM macro pins 1), total negative slack -0.164 ns\n"), REQ, 1, "hold_fast"),
    "fast hold slack negative at the declared period, required": (
        lambda R: corners(R, fsetup="STA period 11 ns\nworst slack max 2.100\nworst slack min -0.004\n"), REQ, 1, "hold_fast"),
    "slow hold negative, required": (
        lambda R: corners(R, slow="STA period 11 ns\nworst slack max -0.453\nworst slack min -0.030\n"
                                  "STA period 12 ns\nworst slack max 0.547\nworst slack min -0.030\n"), REQ, 1, "slow_grid, hold_slow"),
    "slow setup met at no period, required": (
        lambda R: corners(R, slow="STA period 11 ns\nworst slack max -0.453\nworst slack min 0.120\n"), REQ, 1, "slow_grid, setup_slow"),
    "fast setup fails at the declared period, required": (
        lambda R: corners(R, fsetup="STA period 11 ns\nworst slack max -0.050\nworst slack min 0.005\n"), REQ, 1, "setup_fast"),
    "fast setup run at another period only, required": (
        lambda R: corners(R, fsetup="STA period 12 ns\nworst slack max 1.100\nworst slack min 0.005\n"), REQ, 1, "setup_fast, hold_fast"),
    "fast setup not run, required": (lambda R: corners(R, fsetup=False), REQ, 1, "setup_fast, hold_fast, corners_spef"),
    "corner logs read another SPEF, required": (
        lambda R: corners(R, spef="parasitics: /work/runs/chip/v/6_final.spef\n"), REQ, 1, "corners_spef"),
    "slow sweep stopped after one passing period": (
        lambda R: corners(R, slow="STA period 12 ns\nworst slack max 0.4\nworst slack min 0.1\n"), REQ, 1, "slow_grid"),
    "slow sweep repeated a period": (
        lambda R: (corners(R), edit(R, "corners/slow_setup.log", lambda t: t.replace("period 21 ", "period 20 "))),
        REQ, 1, "slow_grid"),
    "fast hold slack missing": (
        lambda R: corners(R, fsetup="STA period 11 ns\nworst slack max 2.100\n"), REQ, 1, "hold_fast"),
    "typical timing without fill extraction": (
        lambda R: edit(R, "rcx/sta_fmax.log", lambda t: t.replace(SPEF, "parasitics: none\n")), [], 1, "timing"),
    "corner SPEF from another run with same directory names": (
        lambda R: corners(R, spef=SPEF.replace("/chip/", "/other/")), REQ, 1, "corners_spef"),
    "duplicate test and fusion mode": (
        lambda R: edit(R, "nt_icarus.json", lambda t: t.replace('"p1"', '"p0"')), [], 1, "nt_icarus"),
    "wrong simulator": (
        lambda R: edit(R, "nt_icarus.json", lambda t: t.replace('"icarus"', '"verilator"')), [], 1, "nt_icarus"),
    "no output words checked": (
        lambda R: edit(R, "nt_icarus.json", lambda t: t.replace('"checked": 10', '"checked": 0')), [], 1, "nt_icarus"),
    "cycle counts missing on both sides": (
        lambda R: edit(R, "nt_verilator.json", lambda t: t.replace("1000", "null")), [], 1, "nt_verilator"),

}
fails = 0
for name, (mutate, args, want, exp) in CASES.items():
    root = tempfile.mkdtemp()
    try:
        R = good(root)
        if mutate:
            mutate(R)
        p = subprocess.run([sys.executable, os.path.join(HERE, "signoff_verdict.py"), R] + args, capture_output=True, text=True)
        last = p.stdout.strip().split("\n")[-1] if p.stdout.strip() else p.stderr.strip().split("\n")[-1]
        ok = p.returncode == want and (last == "VERDICT PASS" if want == 0 else last == "VERDICT FAIL: " + exp)
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {p.returncode}, {last}")
        if not ok:
            print(p.stdout + p.stderr)
    finally:
        shutil.rmtree(root)
print(f"test_signoff_verdict: {len(CASES) - fails} of {len(CASES)} cases as expected")
sys.exit(1 if fails else 0)
