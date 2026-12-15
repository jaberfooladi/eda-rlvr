#!/usr/bin/env python3
"""Strict verdict of a sign-off directory: the chain may call a
layout done only when every check passed on the same final GDS and at the declared clock period. Checks, each PASS
or FAIL with its numbers:

  gds         final_gds.sha256 present: the hash H every other check must name
  route       the repair variant's status (../status.txt) says OK, i.e. detailed routing 0 violations,
              antenna check 0 net violations, no net without wire and ORFS's final check passed
  drc_<deck>  minimal and maximal deck: klayout and report exit 0, complete report, 0 markers, GDS hash H
  lvs         verdict MATCH (deck match and the port check), 0 ports missing or extra, on GDS H itself or on a
              flattened copy of H whose geometry was checked twice: per-layer shape counts and areas
              (lvs/flatten.log) and a layer-by-layer geometric XOR with 0 differences naming both hashes
              (lvs/xor/xor_result.txt, signoff/gds_xor_check.sh); the scope (black boxes, fill) is printed with it
  timing      typical corner (1.20 V, 25 C) with the fill of GDS H in the extraction, at the declared period P
              (--period P, else the first number of declared_period.txt): setup and hold worst slack >= 0 at P
              exactly, 0 violating hold endpoints; the shortest met period is printed as information only
  nt_<sim>    netlist tests on the final netlist: the expected number of programs (Verilator 39, Icarus 3),
              each ok, 0 mismatches, 0 errors, netlist and RTL cycle counts equal
With --require-corners (corners/, signoff/run_corners.sh, same fill-aware SPEF):
  setup_slow  slow corner (1.08 V, 125 C): setup met at some period run; the shortest one is reported (setup limit at
              the slow corner, not an all-corner operating frequency)
  slow_grid   one slow-corner setup and hold result at each of P through P+10 ns
  hold_slow   slow corner: worst hold slack >= 0 over every period run
  setup_fast  fast corner (1.32 V, -40 C cells, -55 C SRAM macros): setup worst slack >= 0 at P
  hold_fast   fast corner: 0 violating hold endpoints, and worst hold slack >= 0 at P
  corners_spef every corner log read the fill-aware SPEF of this directory (rcx/fill.spef)
Without it, the corner results present are printed as INFO.
Prints "VERDICT PASS" and exits 0 only if all checks pass; otherwise "VERDICT FAIL: <checks>" and exit 1.
    python3 signoff/signoff_verdict.py <signoff dir> [--period 14] [--require-corners] [--expect-verilator 39] [--expect-icarus 3]
"""
import json
import os
import re
import sys

R = sys.argv[1]
ev = int(sys.argv[sys.argv.index("--expect-verilator") + 1]) if "--expect-verilator" in sys.argv else 39
ei = int(sys.argv[sys.argv.index("--expect-icarus") + 1]) if "--expect-icarus" in sys.argv else 3
checks = []


def check(name, ok, detail):
    checks.append((name, bool(ok)))
    print(f"CHECK {name} {'PASS' if ok else 'FAIL'} {detail}")


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None


def sha_of(text):
    m = re.search(r"\b([0-9a-f]{64})\b", text or "")
    return m.group(1) if m else None


def sta_rows(text):
    """Rows of signoff/sta_fmax.tcl output: period, worst setup slack (max), worst hold slack (min)."""
    rows, cur = [], None
    for line in (text or "").split("\n"):
        m = re.match(r"STA period ([\d.]+)", line.strip())
        if m:
            cur = {"period": float(m.group(1))}
            rows.append(cur)
            continue
        m = re.match(r"worst slack (max|min) ([-\d.eE+]+)", line.strip())
        if m and cur is not None:
            cur[m.group(1)] = float(m.group(2))
    return rows


def at(rows, p):
    return next((r for r in rows if p is not None and abs(r["period"] - p) < 1e-6), None)


def fmt(r, k):
    return f"{r[k]:+.3f} ns" if r is not None and k in r else "?"


if "--period" in sys.argv:
    P, psrc = float(sys.argv[sys.argv.index("--period") + 1]), "--period"
else:
    m = re.match(r"\s*([\d.]+)", read(os.path.join(R, "declared_period.txt")) or "")
    P, psrc = (float(m.group(1)), "declared_period.txt") if m else (None, None)

H = sha_of(read(os.path.join(R, "final_gds.sha256")))
check("gds", H, f"final GDS sha256 {H}" if H else "final_gds.sha256 missing")
st = read(os.path.join(os.path.dirname(os.path.normpath(R)), "status.txt"))
check("route", st and st.startswith("OK"), (st or "no status.txt of the repair variant").strip().split("\n")[0])

for deck in ("minimal", "maximal"):
    d = os.path.join(R, "drc")
    rc = (read(os.path.join(d, f"drc_{deck}.rc")) or "").split()
    js = read(os.path.join(d, f"drc_{deck}.json"))
    h = sha_of(read(os.path.join(d, "gds.sha256")))
    rep = read(os.path.join(d, f"drc_{deck}.lyrdb")) or ""
    try:
        n = json.loads(js)["markers"] if js else None
    except (ValueError, KeyError):
        n = None
    ok = len(rc) >= 2 and rc[0] == "0" and rc[1] == "0" and "</report-database>" in rep and n == 0 and H and h == H
    check(f"drc_{deck}", ok, f"exit {rc[:2]}, complete report {'</report-database>' in rep}, markers {n}, GDS hash {'equal' if h == H else h}")

# An overnight replacement can move from lvs3 to lvs after the old worker
# exits. Open its directory once: an in-progress rename cannot mix two runs.
selection_path = os.path.join(R, "lvs_selection.json")
selection = None
locations = ["lvs"]
if os.path.lexists(selection_path):
    try:
        selection = json.loads(read(selection_path) or "")
        if not isinstance(selection, dict) or not re.fullmatch(r"lvs[0-9]+", selection["directory"]):
            raise ValueError("invalid replacement directory")
        locations.insert(0, selection["directory"])
    except (ValueError, KeyError, TypeError):
        selection, locations = {}, []

evidence = {}
source = "unavailable"
for source in locations:
    try:
        folder = os.open(os.path.join(R, source), os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        continue
    try:
        for name in ("lvs/result.txt", "flatten_pair.sha256", "flatten.log", "xor/xor_result.txt"):
            try:
                fd = os.open(name, os.O_RDONLY, dir_fd=folder)
                with os.fdopen(fd, encoding="utf-8", errors="replace") as report:
                    evidence[name] = report.read()
            except OSError:
                evidence[name] = ""
    finally:
        os.close(folder)
    break

res = evidence.get("lvs/result.txt", "")
first = res.split("\n")[0]
ports = re.search(r"(\d+) missing in layout, (\d+) extra in layout", res)
gl = [l for l in res.split("\n") if re.match(r"^[0-9a-f]{64}\s", l)]
h = sha_of(gl[0]) if gl else None
# LVS on a copy with the via and fill cells flattened: accepted when the copy was made from GDS H, the flattening's
# own check found the per-layer counts and areas unchanged (lvs/flatten_pair.sha256: input line, then copy line),
# and the geometric XOR of H against the copy found no difference on any layer (lvs/xor/xor_result.txt)
pair = [sha_of(l) for l in evidence.get("flatten_pair.sha256", "").strip().split("\n") if sha_of(l)]
xr = evidence.get("xor/xor_result.txt", "").strip().split("\n")
xh = [sha_of(l) for l in xr[1:] if sha_of(l)]
xor_ok = xr[0].startswith("XOR differences 0 ") and len(pair) == 2 and xh == pair
flat_ok = len(pair) == 2 and pair[0] == H and "geometry unchanged" in evidence.get("flatten.log", "") and xor_ok
same = H and (h == H or (flat_ok and h == pair[1]))
ok = first.startswith("verdict MATCH ") and ports and ports.groups() == ("0", "0") and same
if selection is not None:
    deck = re.search(r", deck ([^()]+)\)$", first)
    ok = (ok and flat_ok and pair == [selection.get("gds_sha256"), selection.get("flat_sha256")]
          and len(gl) == 2 and h == pair[1] and sha_of(gl[1]) == selection.get("cdl_sha256")
          and deck is not None and deck.group(1) == selection.get("deck"))
scope = re.search(r"\((.*)\)", first)
if h == H:
    gtxt = "H"
elif same:
    gtxt = "flattened copy of H, counts, areas and XOR checked"
elif len(pair) == 2 and h == pair[1]:
    gtxt = (f"flattened copy, not accepted: copy of {'H' if pair[0] == H else pair[0]}, count check "
            f"{'found' if 'geometry unchanged' in evidence.get('flatten.log', '') else 'missing'}, "
            f"XOR {xr[0][:40] if xr[0] else 'missing'}{'' if xh == pair or not xr[0] else ' on other files'}")
else:
    gtxt = str(h)
check("lvs", ok, f"{first.split(' (')[0] or 'no result'}; ports {ports.groups() if ports else None}; GDS {gtxt}; "
      f"records {source}; scope: {scope.group(1) if scope else '?'}")

# Logs may be replayed on a different host. Match the variant and sign-off
# directory as path components, then require every run to name the same SPEF.
def spef_path(log):
    paths = re.findall(r"^parasitics: (\S+)$", log or "", re.M)
    return os.path.normpath(paths[0]) if len(paths) == 1 else None


def is_fill_spef(path):
    suffix = os.path.normpath(os.path.abspath(R)).split(os.sep)[-2:] + ["rcx", "fill.spef"]
    return path is not None and path.split("/")[-4:] == suffix


typical = read(os.path.join(R, "rcx", "sta_fmax.log"))
typ_spef = spef_path(typical)
rows = sta_rows(typical)
hold = read(os.path.join(R, "rcx", "hold_endpoints.log")) or ""
h = sha_of(read(os.path.join(R, "rcx", "gds.sha256")))
met = [r for r in sorted(rows, key=lambda r: r["period"]) if r.get("max", -1) >= 0 and r.get("min", -1) >= 0]
r0 = at(rows, P)
hv = re.search(r"HOLD violating endpoints (\d+)", hold)
typical_spef_ok = is_fill_spef(typ_spef) and spef_path(hold) == typ_spef
ok = typical_spef_ok and P is not None and r0 is not None and r0.get("max", -1) >= 0 and r0.get("min", -1) >= 0 and hv and hv.group(1) == "0" and H and h == H
if P is None:
    ptxt = "no declared period (--period or declared_period.txt)"
elif r0 is None:
    ptxt = f"declared period {P:g} ns ({psrc}) not among the periods run {[r['period'] for r in rows]}"
else:
    ptxt = (f"typical corner (1.20 V, 25 C) with fill at the declared period {P:g} ns ({1000 / P:.1f} MHz, {psrc}): "
            f"setup {fmt(r0, 'max')}, hold {fmt(r0, 'min')}")
check("timing", ok, ptxt + (f"; shortest met period {met[0]['period']:g} ns (information)" if met else "; no period met") +
      f"; fill SPEF {typ_spef if typical_spef_ok else 'missing or inconsistent'}; hold violating endpoints {hv.group(1) if hv else '?'}; GDS hash {'equal' if h == H else h}")

for sim, want in (("verilator", ev), ("icarus", ei)):
    js = read(os.path.join(R, f"nt_{sim}.json"))
    try:
        rs = json.loads(js)["results"] if js else []
    except (ValueError, KeyError):
        rs = []
    good = [r for r in rs if r.get("sim") == sim and r.get("test") and r.get("fuse")
            and r.get("ok") is True and r.get("mism") == 0 and r.get("err") == 0 and not r.get("errors")
            and r.get("netlist_pass") == 1 and r.get("rtl_pass") == 1
            and type(r.get("checked")) is int and r["checked"] > 0
            and type(r.get("netlist_cycles")) is int and r["netlist_cycles"] > 0
            and r["netlist_cycles"] == r.get("rtl_cycles")]
    programs = {(r["test"], r["fuse"]) for r in good}
    check(f"nt_{sim}", want > 0 and len(rs) == len(good) == len(programs) == want,
          f"{len(good)} of {len(rs)} programs pass, {len(programs)} distinct (expected {want})")

req = "--require-corners" in sys.argv
C = os.path.join(R, "corners")
fh, ss, fs = (read(os.path.join(C, f)) for f in ("fast_hold.log", "slow_setup.log", "fast_setup.log"))
if req or any(t is not None for t in (fh, ss, fs)):
    hv = re.search(r"HOLD violating endpoints (\d+)", fh or "")
    srows, frows = sta_rows(ss), sta_rows(fs)
    smet = [r for r in sorted(srows, key=lambda r: r["period"]) if r.get("max", -1) >= 0]
    smiss = [r["period"] for r in sorted(srows, key=lambda r: r["period"]) if r.get("max", -1) < 0]
    smin = [r["min"] for r in srows if "min" in r]
    fr = at(frows, P)
    spefs = {name: spef_path(log) for name, log in (("slow", ss), ("fast setup", fs), ("fast hold", fh))}
    spef_ok = is_fill_spef(typ_spef) and all(path == typ_spef for path in spefs.values())
    expected = [P + i for i in range(11)] if P is not None else []
    periods = [r["period"] for r in srows]
    grid_ok = bool(expected) and sorted(periods) == expected and all("max" in r and "min" in r for r in srows)
    results = [
        ("slow_grid", grid_ok, f"slow setup and hold expected at {expected} ns; periods in log {periods}"),
        ("setup_slow", bool(smet), f"slow corner (1.08 V, 125 C): setup met from {smet[0]['period']:g} ns "
         f"({1000 / smet[0]['period']:.1f} MHz, {fmt(smet[0], 'max')}), not met at "
         f"{', '.join(f'{p:g} ns' for p in smiss) or 'no period run'}" if smet
         else f"slow corner: setup met at no period run {[r['period'] for r in srows]}"),
        ("hold_slow", bool(smin) and min(smin) >= 0, f"slow corner: worst hold slack {min(smin):+.3f} ns over {len(smin)} periods"
         if smin else "slow corner: no hold slack in the log"),
        ("setup_fast", fr is not None and fr.get("max", -1) >= 0, f"fast corner (1.32 V, -40 C cells, -55 C SRAM): setup at "
         f"the declared period {P:g} ns {fmt(fr, 'max')}" if fr is not None else
         f"fast corner: no setup run at the declared period {P if P is None else f'{P:g} ns'}"),
        ("hold_fast", hv is not None and hv.group(1) == "0" and (fr is not None and fr.get("min", -1) >= 0),
         f"fast corner: hold violating endpoints {hv.group(1) if hv else '?'}, worst hold slack {fmt(fr, 'min')}"),
        ("corners_spef", spef_ok, f"SPEF read: {spefs}, typical {typ_spef}"),
    ]
    for name, ok, detail in results:
        if req:
            check(name, ok, detail)
        else:
            print(f"INFO {name} (not required) {'pass' if ok else 'fail'}: {detail}")
bad = [n for n, ok in checks if not ok]
print("VERDICT PASS" if not bad else "VERDICT FAIL: " + ", ".join(bad))
sys.exit(0 if not bad else 1)
