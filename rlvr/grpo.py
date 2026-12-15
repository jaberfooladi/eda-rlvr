#!/usr/bin/env python3
"""GRPO with simulator-verified rewards for Verilog generation.

One GPU, LoRA adapters, Hugging Face generation. Each step samples a group of
completions per prompt, scores them with the Icarus Verilog verifier
(verify.py), and takes one policy-gradient step with group-normalised
advantages. With one update per batch the PPO ratio is 1, so clipping is
inactive and the loss reduces to -A * log pi. No KL penalty, no value model.
Groups whose completions all get the same reward carry no signal and are
skipped. Held-out tasks are evaluated with greedy decoding during training.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from tasks import SUITE, prompt as task_prompt, split
from verify import score_many

SYSTEM = "You are an expert digital design engineer who writes correct, synthesizable Verilog."


def chat(tok, task):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(task)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class StopAfterCodeBlock(StoppingCriteria):
    """Stop a sequence once its completion contains a closed ``` block."""

    def __init__(self, tok, start, tick_ids):
        self.tok, self.start, self.tick = tok, start, tick_ids

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, t in enumerate(input_ids[:, -1].tolist()):
            if t in self.tick:
                text = self.tok.decode(input_ids[i, self.start:], skip_special_tokens=True)
                done[i] = text.count("```") >= 2
        return done


@torch.no_grad()
def generate(model, tok, prompts, temperature, max_new, chunk, tick):
    model.eval()
    out = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i:i + chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        start = enc["input_ids"].shape[1]
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, repetition_penalty=1.0,
                  stopping_criteria=StoppingCriteriaList([StopAfterCodeBlock(tok, start, tick)]))
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        seq = model.generate(**enc, **kw)
        for row in seq[:, start:].tolist():
            while row and row[-1] == tok.pad_token_id:
                row.pop()
            out.append((row, tok.decode(row, skip_special_tokens=True)))
    return out


def token_logprobs(logits, targets):
    rows = [torch.log_softmax(l.float(), -1).gather(-1, t[:, None]).squeeze(-1) for l, t in zip(logits, targets)]
    return torch.stack(rows)


def backward_pg(model, tok, prompts, comps, adv, micro, norm, temp=1.0):
    """Accumulate gradients of the policy-gradient loss over micro-batches."""
    model.train()
    dev = model.device
    n_tok = sum(len(c) for c in comps)
    for i in range(0, len(prompts), micro):
        p = tok(prompts[i:i + micro], return_tensors="pt", padding=True, add_special_tokens=False)
        cs = comps[i:i + micro]
        T = max(len(c) for c in cs)
        c_ids = torch.full((len(cs), T), tok.pad_token_id, dtype=torch.long)
        c_msk = torch.zeros((len(cs), T), dtype=torch.long)
        for j, c in enumerate(cs):
            c_ids[j, :len(c)] = torch.tensor(c)
            c_msk[j, :len(c)] = 1
        ids = torch.cat([p["input_ids"], c_ids], 1).to(dev)
        att = torch.cat([p["attention_mask"], c_msk], 1).to(dev)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False,
                       logits_to_keep=T + 1).logits
        lp = token_logprobs(logits[:, -(T + 1):-1, :] / temp, c_ids.to(dev))  # same distribution as sampling
        a = torch.tensor(adv[i:i + micro], device=dev, dtype=torch.float32)[:, None]
        m = c_msk.to(dev).float()
        if norm == "token":   # every token in the batch weighs the same (DAPO-style)
            loss = -(a * lp * m).sum() / n_tok
        else:                 # mean over tokens per sequence, then over sequences (original GRPO)
            loss = -((a * lp * m).sum(-1) / m.sum(-1)).sum() / len(prompts)
        loss.backward()


def evaluate(model, tok, tasks, args, tick, temperature=0.0, n=1):
    prompts = [chat(tok, t) for t in tasks for _ in range(n)]
    gens = generate(model, tok, prompts, temperature, args.max_new, args.gen_chunk, tick)
    res = score_many([(t.tid, g[1]) for t, g in zip([t for t in tasks for _ in range(n)], gens)], args.workers)
    per_task = Counter()
    for t, r in zip([t for t in tasks for _ in range(n)], res):
        per_task[t.tid] += r["pass"] / n
    samples = [{"tid": t.tid, "text": g[1], "stage": r["stage"]}
               for t, g, r in zip([t for t in tasks for _ in range(n)], gens, res)]
    return {"pass1": sum(per_task.values()) / len(tasks), "n_tasks": len(tasks), "samples_per_task": n,
            "temperature": temperature, "stages": dict(Counter(r["stage"] for r in res)),
            "per_task": dict(per_task), "mean_tokens": sum(len(g[0]) for g in gens) / len(gens)}, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--prompts", type=int, default=8, help="prompts per step")
    ap.add_argument("--group", type=int, default=8, help="completions per prompt")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--adv", choices=["grpo", "drgrpo"], default="grpo",
                    help="grpo: (r - mean) / std per group; drgrpo: r - mean")
    ap.add_argument("--norm", choices=["token", "seq"], default="token")
    ap.add_argument("--temp", type=float, default=0.8, help="sampling temperature; log-probs use the same")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--gen-chunk", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-samples", type=int, default=4, help="sampled pass@1 at start and end")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-gb", type=float, default=8.5, help="hard cap on this process's GPU memory")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny evaluation sets, for testing the pipeline")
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

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tick = {i for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))) if s and "`" in s}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5))

    train, id_test, ood_test = split("train"), split("id_test"), split("ood_test")
    ev_id, ev_ood, ev_train = (id_test[:4], ood_test[:4], train[:4]) if args.smoke else (id_test, ood_test, train)
    log = open(out / "log.jsonl", "a")

    def emit(rec):
        rec["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k not in ("per_task",)}), flush=True)

    def full_eval(step, sampled):
        for name, ts in (("id_test", ev_id), ("ood_test", ev_ood), ("train", ev_train)):
            res, samples = evaluate(model, tok, ts, args, tick)
            emit({"type": "eval", "step": step, "split": name, "mode": "greedy", **res})
            with open(out / f"samples_step{step}_{name}_greedy.jsonl", "w") as f:
                f.writelines(json.dumps(s) + "\n" for s in samples)
            if sampled and name != "train":
                res, _ = evaluate(model, tok, ts, args, tick, temperature=0.7, n=args.eval_samples)
                emit({"type": "eval", "step": step, "split": name, "mode": f"sampled_T0.7_n{args.eval_samples}", **res})

    full_eval(0, sampled=not args.smoke)
    if args.eval_only:
        return
    rng = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        batch = rng.sample(train, args.prompts)
        prompts = [chat(tok, t) for t in batch for _ in range(args.group)]
        gens = generate(model, tok, prompts, args.temp, args.max_new, args.gen_chunk, tick)
        t_gen = time.time() - t0
        res = score_many([(t.tid, g[1]) for t, g in zip([t for t in batch for _ in range(args.group)], gens)],
                         args.workers)
        r = torch.tensor([float(x["pass"]) for x in res]).view(args.prompts, args.group)
        a = r - r.mean(1, keepdim=True)
        if args.adv == "grpo":
            a = a / (r.std(1, keepdim=True) + 1e-4)
        a = a.flatten().tolist()
        keep = [i for i, x in enumerate(a) if abs(x) > 1e-6]
        if keep:
            backward_pg(model, tok, [prompts[i] for i in keep], [gens[i][0] for i in keep],
                        [a[i] for i in keep], args.micro, args.norm, args.temp)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        else:
            gnorm = 0.0
        emit({"type": "train", "step": step, "reward": float(r.mean()),
              "informative_groups": int(((r.std(1) > 0).sum())), "trained_seqs": len(keep),
              "mean_tokens": sum(len(g[0]) for g in gens) / len(gens), "grad_norm": gnorm,
              "stages": dict(Counter(x["stage"] for x in res)), "sec": round(time.time() - t0, 1),
              "sec_gen": round(t_gen, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        if step % args.eval_every == 0 or step == args.steps:
            full_eval(step, sampled=step == args.steps and not args.smoke)
    model.save_pretrained(out / "adapter")


if __name__ == "__main__":
    main()
