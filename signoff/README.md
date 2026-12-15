# Sign-off checks

Two checks from a private RTL-to-GDS flow on IHP SG13G2 (OpenROAD-flow-scripts, KLayout decks). Both exist
because a standard check accepted a broken result; see [`docs/agent-lessons.md`](../docs/agent-lessons.md).

- `lvs_port_check.py` compares the top-level ports of the extracted layout netlist with the schematic. The IHP
  LVS deck reports a match when a port wire is cut, because it purges the label-only net together with its
  pin. This check catches that case.
- `signoff_verdict.py` reads a sign-off directory and prints `VERDICT PASS` only when every check passed on the
  same GDS (by SHA-256): both DRC decks complete with zero markers, LVS match plus the port check, timing at
  the declared clock period (and, with `--require-corners`, slow and fast corners), and netlist simulations
  with the expected number of programs. Anything else prints `VERDICT FAIL` with the failing checks.
- `test_signoff_verdict.py` builds a passing directory, then injects 56 single defects (an LVS mismatch, a DRC
  report from another GDS, setup met only at a longer period, a missing corner, ...) and checks that each one
  fails exactly the check it should.

```bash
python3 signoff/test_signoff_verdict.py
```

The directory layout these scripts expect is the one of the private flow; they are published as examples of
strict, tested verdicts rather than as a drop-in tool.
