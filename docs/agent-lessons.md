# What broke when coding agents ran a long RTL-to-GDS flow

From November to December 2026, LLM coding agents ran most of the commands in a private project that took
AI accelerator designs from RTL to sign-off layouts on IHP's open 130 nm process (SG13G2), with
OpenROAD-flow-scripts, Yosys, KLayout, Verilator and Icarus Verilog. Single steps ran for hours to days: the
detailed routing of one chip took 69 hours. The project kept a failure log in which every entry records what
happened, what it cost, the cause, and the rule or automatic check that prevents it now. This page is a
shortened version of that log, grouped by the kind of failure. Two of the checks are in [`signoff/`](../signoff).

## Verifiers that accepted broken results

| What happened | Cause | Rule now |
|---|---|---|
| A cut port wire passed the standard LVS deck (negative control on a small design) | the deck purges a label-only net together with its pin, so the open disappears instead of being reported | a port comparison after every LVS match (`signoff/lvs_port_check.py`) |
| A sign-off chain would have reported success after an LVS mismatch (found in an independent review before use) | the script printed "SIGNOFF DONE" after waiting for its checks, whatever they returned, and the chain took that string as success | one strict verdict (`signoff/signoff_verdict.py`), tested with 56 injected failures |
| The verdict's timing check would have passed a chip declared at 14 ns that met only 15 ns | it asked whether some period was met, not the declared one | timing at the declared period exactly, at the typical, slow and fast corners |
| The LVS of a flattened copy was accepted because shape counts and areas matched | equal counts do not exclude a moved shape | a layer-by-layer geometric XOR with zero differences |
| A timing repair reported an endpoint as met that was not fixed | its trial deleted the routed wire and re-estimated the net from the global route | after every repair, check that each violating endpoint received a change |
| A placement-based hold estimate gave 38 failing endpoints where the extraction with fill gave 8, ranked differently | estimates before routing do not size a fix | decisions on hold timing use an extraction of the routed layout |

## Tools that did something other than their name or log suggested

| What happened | Cause | Rule now |
|---|---|---|
| The base parasitics file was overwritten | `estimate_parasitics -spef_file` writes the file; it does not read it | tools get copies of evidence files |
| Timing sweeps silently dropped every input and output delay (142 and 64 on the test chip went to 0) | the sweep re-created the clock under another name, and OpenSTA replaced it | redefine the design's own clock and test that the delays survive |
| A sign-off run looked stuck in one step for hours | the LVS deck writes its log one line late (buffered output), so the last visible line is the step before the running one | the log is read as one line behind: a step is done only when the line after it has appeared |
| The schematic reader of the LVS deck merged distinct nets (210 pairs on one chip) | it deleted every `[`, `]`, `$` and `/` from element lines | a reader that keeps net names, checked with a two-net test and a cut-pin control |
| A run meant to skip the 14-hour rule decks started them | `${DECKS:-minimal maximal}` treats an empty value as unset | `${DECKS-...}`, and the run prints the decks it will use at its start |
| A keep-out file was not found | bash expands prefix assignments in order, so a later variable used the new value of an earlier one | never reuse a variable inside the prefix that reassigns it |

## Agent process failures

| What happened | Cost | Rule now |
|---|---|---|
| Two causes of an LVS stall were tested with full-chip runs before anyone counted the inputs; the cause was 488,977 device-less fill instances in the schematic | about 15 hours of runs | count first; test a cause on the cheapest case that can show it |
| A count written into the log without its basis was wrong (481,644 instead of 488,977) | a wrong number in the record, found in review | every count names its level and comes from a kept script |
| `pkill -f` from an SSH command killed the agent's own shell; a later kill check read `/proc/<pid>/cmdline` with spaces instead of NUL separators, killed nothing, and a second copy of a job started on the same files | minutes, twice | stop only verified PIDs; confirm the old job is gone before a replacement starts |
| A script was edited after it had started, and bash kept running the old version | a restart | change a started script only by stopping and restarting it |
| A wait loop ended at once because its process pattern never matched the job | not recorded | wait for an end line that the job writes itself |
| The laptop slept during a long wait and every watcher died with the SSH socket | a night of monitoring | jobs on the server write their own end lines and finish without the laptop |
| A new sign-off requirement (hold at the fast corner) was added without checking whether the chip could meet it; the verdict would very likely have failed after a two-day run | none, found before use | the hold fix runs before the repair rounds, from an extraction of the routed layout |

## The pre-flight checklist that came out of it

1. Small first, end to end: run a new script on a small design (minutes) through every step, including its
   final verdict, before the full chip.
2. Scale check: compare input sizes with the last run that worked; an unexplained factor above about 1.2 stops
   the run.
3. Nothing discards a long result: save it before any check that can reject it.
4. Success is checked, not printed: a chain ends only on a strict verdict, and that verdict is tested with
   injected failures.
5. Evidence files are copies.
6. Stop only what you verified.
7. Corners from the start, at the declared clock period.
8. Remote commands run in bash, never in the server's default shell.
