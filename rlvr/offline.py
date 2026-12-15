#!/usr/bin/env python3
"""Offline baselines that use the same verifier as GRPO: rejection-sampling fine-tuning and DPO.

Both start from one round of samples drawn from the base model (K completions per training
prompt, same temperature as GRPO), labelled pass or fail by the verifier.

rft: supervised fine-tuning on the passing samples, loss on completion tokens only.
dpo: direct preference optimisation on pairs from the same prompt (a passing completion is
     preferred over a failing one); the reference model is the base model (adapter disabled).
"""
import argparse
import itertools
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import chat, evaluate, generate, token_logprobs
from tasks import split
from verify import score_many


def comp_logprobs(model, tok, prompts, comps):
    """Sum of completion-token log-probs per sequence, and the number of completion tokens."""
    dev = model.device
    p = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    T = max(len(c) for c in comps)
    c_ids = torch.full((len(comps), T), tok.pad_token_id, dtype=torch.long)
    c_msk = torch.zeros((len(comps), T))
    for j, c in enumerate(comps):
        c_ids[j, :len(c)] = torch.tensor(c)
        c_msk[j, :len(c)] = 1
    ids = torch.cat([p["input_ids"], c_ids], 1).to(dev)
    att = torch.cat([p["attention_mask"], c_msk.long()], 1).to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False,
                   logits_to_keep=T + 1).logits
    lp = token_logprobs(logits[:, -(T + 1):-1, :], c_ids.to(dev))
    m = c_msk.to(dev)
    return (lp * m).sum(-1), m.sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["rft", "dpo"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", required=True, help="cache file for the base-model samples")
    ap.add_argument("--k", type=int, default=16, help="samples per training prompt")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--gen-chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16, help="sequences (rft) or pairs (dpo) per step")
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--pairs-per-prompt", type=int, default=8)
    ap.add_argument("--eval-samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-gb", type=float, default=8.5)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    if free < args.max_gb * 1e9:
        raise SystemExit(f"only {free / 1e9:.1f} GB free on the GPU, need {args.max_gb} GB")
    torch.cuda.set_per_process_memory_fraction(args.max_gb * 1e9 / total)
    log = open(out / "log.jsonl", "a")

    def emit(rec):
        rec["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "per_task"}), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    tick = {i for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))) if s and "`" in s}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    train = split("train")

    cache = Path(args.samples)
    if cache.exists():
        recs = [json.loads(line) for line in open(cache)]
    else:
        prompts = [chat(tok, t) for t in train for _ in range(args.k)]
        gens = generate(model, tok, prompts, args.temp, args.max_new, args.gen_chunk, tick)
        tids = [t.tid for t in train for _ in range(args.k)]
        res = score_many(list(zip(tids, [g[1] for g in gens])), args.workers)
        recs = [{"tid": tid, "ids": g[0], "text": g[1], "pass": r["pass"], "stage": r["stage"]}
                for tid, g, r in zip(tids, gens, res)]
        with open(cache, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
    emit({"type": "samples", "n": len(recs), "pass_rate": sum(r["pass"] for r in recs) / len(recs),
          "stages": dict(Counter(r["stage"] for r in recs))})

    by_task = {}
    for r in recs:
        by_task.setdefault(r["tid"], []).append(r)
    task_of = {t.tid: t for t in train}
    rng = random.Random(args.seed)
    if args.method == "rft":
        data, seen = [], set()
        for tid, rs in by_task.items():
            for r in rs:
                if r["pass"] and (tid, r["text"]) not in seen:
                    seen.add((tid, r["text"]))
                    data.append((chat(tok, task_of[tid]), r["ids"]))
    else:
        data = []
        for tid, rs in by_task.items():
            good = [r for r in rs if r["pass"]]
            bad = [r for r in rs if not r["pass"]]
            combos = list(itertools.product(good, bad))
            rng.shuffle(combos)
            data += [(chat(tok, task_of[tid]), w["ids"], l["ids"]) for w, l in combos[:args.pairs_per_prompt]]
    emit({"type": "data", "method": args.method, "n": len(data),
          "prompts": len({d[0] for d in data})})

    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    if args.method == "dpo":  # reference log-probs from the base model
        model.eval()
        ref = []
        with torch.no_grad(), model.disable_adapter():
            for i in range(0, len(data), args.micro):
                part = data[i:i + args.micro]
                lw, _ = comp_logprobs(model, tok, [d[0] for d in part], [d[1] for d in part])
                ll, _ = comp_logprobs(model, tok, [d[0] for d in part], [d[2] for d in part])
                ref += list(zip(lw.tolist(), ll.tolist()))
        data = [d + r for d, r in zip(data, ref)]

    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(data)
        for i in range(0, len(data), args.batch):
            batch = data[i:i + args.batch]
            model.train()
            t0, tot, acc = time.time(), 0.0, 0
            n_tok = sum(len(d[1]) for d in batch)
            for j in range(0, len(batch), args.micro):
                part = batch[j:j + args.micro]
                if args.method == "rft":
                    lp, _ = comp_logprobs(model, tok, [d[0] for d in part], [d[1] for d in part])
                    loss = -lp.sum() / n_tok
                else:
                    lw, _ = comp_logprobs(model, tok, [d[0] for d in part], [d[1] for d in part])
                    ll, _ = comp_logprobs(model, tok, [d[0] for d in part], [d[2] for d in part])
                    rw = torch.tensor([d[3] for d in part], device=lw.device)
                    rl = torch.tensor([d[4] for d in part], device=lw.device)
                    z = args.beta * ((lw - rw) - (ll - rl))
                    loss = -F.logsigmoid(z).sum() / len(batch)
                    acc += int((z > 0).sum())
                loss.backward()
                tot += float(loss)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            emit({"type": f"train_{args.method}", "step": step, "epoch": epoch, "loss": tot,
                  "pref_acc": acc / len(batch) if args.method == "dpo" else None, "grad_norm": gnorm,
                  "sec": round(time.time() - t0, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})

    class EvalArgs:
        max_new, gen_chunk, workers = args.max_new, args.gen_chunk, args.workers
    for name in ("id_test", "ood_test", "train"):
        ts = split(name)
        res, samples = evaluate(model, tok, ts, EvalArgs, tick)
        emit({"type": "eval", "step": step, "split": name, "mode": "greedy", **res})
        with open(out / f"samples_final_{name}_greedy.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in samples)
        if name != "train":
            res, _ = evaluate(model, tok, ts, EvalArgs, tick, temperature=0.7, n=args.eval_samples)
            emit({"type": "eval", "step": step, "split": name, "mode": f"sampled_T0.7_n{args.eval_samples}", **res})
    model.save_pretrained(out / "adapter")


if __name__ == "__main__":
    main()
