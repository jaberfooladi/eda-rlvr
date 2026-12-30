# A small language model learns Verilog with a simulator as judge

[![check](https://github.com/jaberfooladi/eda-rlvr/actions/workflows/check.yml/badge.svg)](https://github.com/jaberfooladi/eda-rlvr/actions/workflows/check.yml)

The model gets a task in words and writes a circuit in Verilog. Icarus Verilog simulates it, and only a circuit whose outputs are all right earns
a reward. After 120 training steps, about 25 minutes on one shared GPU, a code model with 1.5 billion parameters solves far more tasks than before:

| Tasks solved, one answer per task | Before | After, mean of three training runs |
|---|---|---|
| 32 new versions of the kinds of task used in training | 34 % | **92 %** |
| 41 tasks of six kinds that training never used | 20 % | **48 %** |

The tasks are small circuits such as adders, counters and encoders, not whole chips. On the six new kinds the three runs differ a lot: 37, 54 and 54 %.

## Check it in one minute

```sh
git clone https://github.com/jaberfooladi/eda-rlvr
cd eda-rlvr
python3 check.py
```

The answers of all models are saved in `results/`. The program runs them through the simulator again and compares the counts with the tables on this
page. It needs Python 3.9 or newer and [Icarus Verilog](https://github.com/steveicarus/iverilog), no GPU and no model, and takes less than a minute. The
commands for the training itself are under [Reproduce](#reproduce).

## What is here

- [`rlvr/`](rlvr): the tasks, the judge, the training by reinforcement learning (GRPO on Qwen2.5-Coder-1.5B-Instruct), and rejection-sampling
  fine-tuning and DPO on the same judge as baselines
- [`results/`](results): settings, logs and answers of every run
- [`signoff/`](signoff): two checks from a flow from RTL to layout on IHP's open 130 nm process. One finds a cut port wire that the standard LVS deck
  reports as a match. The other is a sign-off verdict, tested with 56 injected failures.
- [`docs/agent-lessons.md`](docs/agent-lessons.md): what broke in that flow within some weeks, and the rule that each failure led to

## RL with verifiable rewards for Verilog

**Tasks.** 151 tasks in 24 families: 15 combinational (adders, comparators, encoders, Gray code, an ALU, ...)
and 9 sequential (counters, shift registers, an LFSR, sequence detectors, ...). Each task has a natural-language
specification, a port list, a Python reference model and a golden Verilog design. Six families (absolute
difference, Gray to binary, saturating add, count leading zeros, periodic pulse, running maximum) never appear
in training and form the out-of-distribution (OOD) test set, 41 tasks. One third of the parameter variants of
every other family form the in-distribution (ID) test set, 32 tasks. The remaining 78 tasks are used for
training.

**Verifier.** [`rlvr/verify.py`](rlvr/verify.py) gives reward 1 when a completion compiles with Icarus Verilog
and every output matches the reference model on the test vectors (all input combinations up to 8 input bits,
otherwise 152 vectors; 64 clock cycles with random resets for sequential tasks), and 0 otherwise. Expected
values never enter the simulation: the testbench prints the design's outputs tagged with a random nonce, and
the comparison happens in Python. System tasks other than `$signed`, `$unsigned` and `$clog2`, compiler
directives, `initial` blocks and `force`/`release` are rejected before compilation, so a design cannot print
its own success, stop the simulation early or read files. The tests check that every golden design passes,
that a copy with one output bit flipped fails for every task, and that these cheating attempts are rejected.

**Training.** GRPO with LoRA (rank 32 on all linear layers) on one shared L40 GPU, capped at 8.5 GB: 8 prompts
and 8 completions per prompt per step, temperature 0.8 (the log-probabilities use the same temperature),
group-normalised advantages, a token-level loss, no KL penalty, one update per batch, and groups whose
completions all get the same reward skipped. 120 steps at learning rate 4e-5.
The held-out sets are evaluated with greedy decoding at steps 0, 40, 80 and 120, and with 4 samples per task at
temperature 0.7 at the start and the end.

**Baselines.** All three use the same verifier and samples drawn once from the base model. With 16 samples per
training prompt (1,248 verifier calls, against 7,680 for a GRPO run), rejection-sampling fine-tuning trains on
the passing samples and DPO on pairs of a passing and a failing completion of the same prompt (beta 0.1, the base
model as reference). A second rejection-sampling run draws 96 samples per prompt (7,488 verifier calls), close
to the GRPO budget.
Rejection-sampling fine-tuning uses a usual LoRA fine-tuning rate (1e-4, 3 epochs); DPO uses 2e-5 for 3
epochs.

## Results

Pass@1 on the two held-out sets, in percent. Greedy decoding scores one completion per task; "sampled" is the
mean over 4 completions per task at temperature 0.7. The variants are the 32 held-out parameter variants of the
18 training families, and the families are the 41 tasks of the six families never seen in training.

| method | completions verified in training | variants, greedy | families, greedy | variants, sampled | families, sampled |
|---|---:|---:|---:|---:|---:|
| base model | 0 | 34.4 | 19.5 | 23.4 | 11.6 |
| DPO, one round of base-model samples | 1,248 | 34.4 | 22.0 | 37.5 | 22.0 |
| rejection-sampling fine-tuning, one round | 1,248 | 71.9 | 34.1 | 72.7 | 32.3 |
| rejection-sampling fine-tuning, 96 samples per prompt | 7,488 | 81.2 | 36.6 | 70.3 | 33.5 |
| GRPO, 120 steps, mean (SD) of 3 seeds | 7,680 | 91.7 (3.9) | 48.0 (8.0) | 91.7 (3.9) | 46.5 (5.2) |
| GRPO, seeds 1, 2 and 3 | 7,680 each | 96.9, 87.5, 90.6 | 53.7, 36.6, 53.7 | 96.9, 87.5, 90.6 | 46.3, 40.2, 53.0 |

SD is the population standard deviation across seeds. Each GRPO run took about 25 minutes and used at most
5.9 GB of GPU memory.

![Training reward and held-out pass@1 of the three GRPO seeds, with the offline baselines](results/figures/grpo_curves.png)

GRPO raised greedy pass@1 in every seed: on the held-out variants to 28, 29 and 31 of 32 tasks from 11 for the
base model, and on the held-out families to 15, 22 and 22 of 41 tasks from 8. Sampled pass@1 rose further than
greedy pass@1 (on the variants from 23.4% to 91.7%), so the trained policy also varies much less from one
sample to the next.

On the held-out families the gain comes from two of the five families that the base model failed. Running
maximum went from 0 to 6 of 6 tasks in every seed, and saturating add from 0 to 8 of 8 in two seeds and to 1 of
8 in the third. Count leading zeros, Gray to binary and the periodic pulse stayed at 0 in every GRPO run, and the base
model already solved absolute difference.

Much of the gain is code that compiles. Before training, 66 of the base model's 151 greedy completions over all
three sets did not compile. Of these, 21 declared an output port a second time as a `reg` in the module body, 18 used a
clock or reset that the module does not have, 17 assigned a wire inside an `always` block and 10 had other syntax
errors. Another 5 used a banned system task. On the held-out families, compile errors and banned constructs fell
from 24 of 41 completions to 0, 0 and 2 in the three seeds, and wrong outputs make up nearly all remaining
failures. Icarus Verilog rejects the redeclared port, as the Verilog standard requires for ANSI-style headers,
while some other tools accept it. Accepting it would raise the base model only from 34.4% to 37.5% on the
variants and leave it at 19.5% on the families ([`rlvr/lenient_ports.py`](rlvr/lenient_ports.py)), because most of those
designs also give wrong outputs.

Rejection-sampling fine-tuning on the 151 distinct passing samples of one round (48 of the 78 training prompts)
was the stronger offline baseline. DPO fitted its 384 training pairs (loss from 0.69 to 0.001, preference
accuracy 1.0 in the last batches) while greedy pass@1 stayed at 34.4% on the variants and rose by 2.5 points on
the families; this is one setting (beta 0.1, learning rate 2e-5, 3 epochs) and was not tuned. These two baselines
verified one sixth of the completions that a GRPO run verifies. At about the GRPO budget, with 838 distinct
passing samples from 62 of the 78 prompts, rejection-sampling fine-tuning reached 81.2% on the variants and 36.6%
on the families (one seed). GRPO scored higher on the variants in all three seeds and on the families in two of
three, with seed 2 equal at 36.6%, and its sampled pass@1 was higher in every seed on both sets. This baseline
also solved one periodic pulse task, which no GRPO run did.

Every passing greedy completion of the three GRPO runs (362 over the three sets) also passes a second,
independently drawn set of test vectors ([`rlvr/recheck.py`](rlvr/recheck.py)), so the policy did not learn the
fixed vectors. One passing completion of the one-round rejection-sampling run and one of DPO fail the new vectors,
so those two scores are one task too high; every passing completion of the larger rejection-sampling run passes. Completions became shorter in every seed, from 133 to 151 tokens on
average over the first 10 steps to 90 to 98 over the last 10.

These results come from one model size, one verifier, three GRPO seeds and one seed per baseline, untuned baselines and small test sets, on
which one task is worth 3.1 points (variants) or 2.4 points (families). Logs, settings and the greedy
completions before and after training are in [`results/`](results).

## Context

These experiments grew out of a private chip design project with an open-source flow from RTL to signed-off GDS. In it,
graph neural network policies trained with reinforcement learning proposed accelerator designs. An accelerator for ResNet-18 that such a policy
designed has passed the layout-rule and connectivity checks of IHP's 130 nm process SG13G2: no violations in both DRC rule decks and an LVS match,
with 76.9 MHz at the typical corner and 14.8 pJ per MAC on chip in simulation. Nothing has been manufactured. That flow and the design policies are
not public.

## Reproduce

```bash
python check.py                        # Icarus Verilog 12 or newer
python rlvr/tests/test_verifier.py
pip install -r requirements.txt        # from here on with a GPU
python rlvr/grpo.py --out runs/grpo_s1 --seed 1
python rlvr/offline.py --method rft --lr 1e-4 --epochs 3 --samples runs/base_samples.jsonl --out runs/rft_s1
python rlvr/offline.py --method rft --k 96 --lr 1e-4 --epochs 3 --samples runs/base_samples_k96.jsonl --out runs/rft96_s1
python rlvr/offline.py --method dpo --lr 2e-5 --epochs 3 --samples runs/base_samples.jsonl --out runs/dpo_s1
python rlvr/summarize.py runs/
python rlvr/plot.py runs/ runs/figures/
python rlvr/recheck.py runs/grpo_s1/samples_step120_ood_test_greedy.jsonl
python rlvr/lenient_ports.py runs/grpo_s1/samples_step0_id_test_greedy.jsonl
python signoff/test_signoff_verdict.py
```

Author: Jaber Fooladi. License: MIT.
