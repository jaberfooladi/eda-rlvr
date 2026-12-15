#!/usr/bin/env python3
"""Port check after LVS: the top-level ports of the layout netlist that KLayout extracted must equal those of
the schematic. The IHP SG13G2 LVS deck reports a match when a port wire is cut, because the label-only net is
purged together with its pin (shown with a negative control on a small design), so the deck's comparison alone
does not prove that every port reaches its driver.
  python3 signoff/lvs_port_check.py <extracted.cir> <schematic.cdl> <top> [--labels <file>]   (exit 1 on a difference)
A port that the schematic leaves unconnected (no element of the top cell uses it, for example unused bus
response inputs) has no net in the layout either, so KLayout drops its pin. Such a port is accepted as present
only if --labels (one label name per line, read from the GDS top cell) shows its label; every other port missing
from the layout netlist still counts, so a cut port wire is still caught."""
import re
import sys


def ports(path, top):
    cur, found = None, None
    for ln in open(path, errors="replace"):
        s = ln.rstrip("\n")
        if cur is not None:
            if s.startswith("+"):
                cur += s[1:].split()
                continue
            found = cur
            break
        tok = s.split()
        if len(tok) >= 2 and tok[0].upper() == ".SUBCKT" and tok[1] == top:
            cur = tok[2:]
    if found is None and cur is not None:
        found = cur
    if found is None:
        sys.exit("lvs_port_check: subckt %s not found in %s" % (top, path))
    return set(p for p in found if "=" not in p)


def used_nets(path, top):
    """Net names used by the elements of the top subcircuit (continuation lines joined)."""
    txt = open(path, errors="replace").read().replace("\n+", " ")
    intop, used = False, set()
    for ln in txt.split("\n"):
        tok = ln.split()
        if not tok or tok[0].startswith("*"):
            continue
        k = tok[0].upper()
        if k == ".SUBCKT":
            intop = len(tok) > 1 and tok[1] == top
            continue
        if k == ".ENDS":
            intop = False
            continue
        if intop:
            nets = [t for t in tok[1:] if "=" not in t and t != "/"]
            used.update(nets[:-1] if k.startswith("X") else nets)
    return used


norm = lambda s: s.replace("\\", "")
args = sys.argv[1:]
labels = None
if "--labels" in args:
    i = args.index("--labels")
    labels = {norm(x.strip()) for x in open(args[i + 1]) if x.strip()}
    del args[i:i + 2]
lay, sch, top = args[:3]
a, b = ports(lay, top), ports(sch, top)
missing, extra = sorted(b - a), sorted(a - b)
used = used_nets(sch, top)
accepted = [p for p in missing if p not in used and labels is not None and norm(p) in labels]
missing = [p for p in missing if p not in accepted]
print("lvs_port_check: %d schematic ports, %d layout ports, %d missing in layout, %d extra in layout"
      % (len(b), len(a), len(missing), len(extra)))
if accepted:
    print("lvs_port_check: %d ports unconnected in the schematic, absent from the layout netlist, each with its label "
          "in the GDS top cell: %s" % (len(accepted), " ".join(norm(p) for p in accepted)))
for p in missing[:50]:
    print("  missing in layout:", p, "(unconnected in the schematic, no label in the GDS)" if p not in used else "")
for p in extra[:50]:
    print("  extra in layout:", p)
sys.exit(1 if missing or extra else 0)
