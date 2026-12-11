"""Step 3: instruction-tune Klyce-1B into a chat model, saved as Hugging Face in klyce-1B-instruct/.

  python finetune.py                                   # smol-smoltalk, 100k conversations, 1 epoch
  python finetune.py --max-examples 30000              # quicker
  python finetune.py --dataset my_chats.jsonl          # your own data
  python finetune.py --dataset "hf:yahma/alpaca-cleaned" --dataset my_chats.jsonl

Accepted record shapes (jsonl/json/csv or Hub datasets):
  {"messages": [{"role": "user"|"assistant"|"system", "content": "..."}, ...]}
  {"conversations": [{"from": "human"|"gpt"|"system", "value": "..."}, ...]}   (ShareGPT)
  {"instruction": ..., "input": ..., "output": ...}   {"prompt": ..., "response": ...}

This is a full fine-tune (all 1B weights) with the same RAM-offload engine as train.py.
Only the assistant replies are trained; system/user turns are masked.
Ctrl+C saves a checkpoint; running the same command again continues.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from klyce_core import (DEFAULT_SYSTEM, restore_args, OffloadEngine, encode_chat, export_hf, fmt_time, human,
                        latest_checkpoint, load_checkpoint, load_tokenizer, lr_at, pick_device, save_checkpoint,
                        setup_backend)
from pretrain.models import PretrainLM

DEFAULT_DATASET = "hf:HuggingFaceTB/smol-smoltalk"
ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
        "model": "assistant", "system": "system"}


def to_messages(rec):
    msgs = rec.get("messages") or rec.get("conversations")
    if msgs:
        out = []
        for m in msgs:
            role = ROLE.get(str(m.get("role", m.get("from", ""))).lower())
            content = m.get("content", m.get("value"))
            if role and isinstance(content, str):
                out.append({"role": role, "content": content})
        return out if any(m["role"] == "assistant" for m in out) else None
    if "instruction" in rec:
        q = rec["instruction"] + (f"\n\n{rec['input']}" if rec.get("input") else "")
        a = rec.get("output") or rec.get("response")
    else:
        q = rec.get("prompt") or rec.get("question")
        a = rec.get("response") or rec.get("completion") or rec.get("answer")
    if not q or not a:
        return None
    return [{"role": "user", "content": str(q)}, {"role": "assistant", "content": str(a)}]


def build_sft_data(args, tok, cache: Path):
    """Tokenize + pack conversations into fixed blocks. Cached, so restarts are instant."""
    if (cache / "ids.npy").exists():
        return np.load(cache / "ids.npy", mmap_mode="r"), np.load(cache / "mask.npy", mmap_mode="r")
    from pretrain.data import iter_records
    from tqdm.auto import tqdm

    sources = args.dataset or [DEFAULT_DATASET]
    ids_all, mask_all, n_conv = [], [], 0
    per_source = args.max_examples // len(sources) if args.max_examples else None
    for src in sources:
        it = iter_records(src)
        it = itertools.islice(it, per_source) if per_source else it
        for rec in tqdm(it, desc=f"tokenizing {src}", total=per_source):
            msgs = to_messages(rec)
            if not msgs:
                continue
            ids, mask = encode_chat(tok, msgs, args.seq_len)
            if not any(mask):
                continue
            ids_all.append(np.asarray(ids, dtype=np.uint16))
            mask_all.append(np.asarray(mask, dtype=np.bool_))
            n_conv += 1
    if not ids_all:
        sys.exit("no usable conversations found")
    # pack whole conversations into blocks of seq_len (no conversation is split across blocks)
    L = args.seq_len
    order = np.random.default_rng(0).permutation(len(ids_all))
    blocks_i, blocks_m, cur_i, cur_m = [], [], [], []
    pad = tok.pad_token_id
    for k in order:
        a, m = ids_all[k], mask_all[k]
        if sum(len(x) for x in cur_i) + len(a) > L:
            blocks_i.append(np.concatenate(cur_i)); blocks_m.append(np.concatenate(cur_m))
            cur_i, cur_m = [], []
        cur_i.append(a); cur_m.append(m)
    if cur_i:
        blocks_i.append(np.concatenate(cur_i)); blocks_m.append(np.concatenate(cur_m))
    ids = np.full((len(blocks_i), L), pad, dtype=np.uint16)
    mask = np.zeros((len(blocks_i), L), dtype=np.bool_)
    for r, (a, m) in enumerate(zip(blocks_i, blocks_m)):
        ids[r, :len(a)] = a
        mask[r, :len(m)] = m
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "ids.npy", ids)
    np.save(cache / "mask.npy", mask)
    trained = int(mask.sum())
    print(f"[sft] {n_conv:,} conversations -> {len(ids):,} packed blocks of {L} tokens, "
          f"{human(trained)} trained tokens ({trained / ids.size:.0%} of the block space)")
    return ids, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="klyce-1B", help="the pretrained Hugging Face folder from train.py")
    ap.add_argument("--out", default="klyce-1B-instruct")
    ap.add_argument("--run", default="runs/klyce-1B-instruct")
    ap.add_argument("--dataset", action="append",
                    help=f"file/folder or hf:repo[:config][@split] (repeatable). Default: {DEFAULT_DATASET}")
    ap.add_argument("--max-examples", type=int, default=100_000, help="0 = use everything")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--save-every-min", type=float, default=30.0)
    ap.add_argument("--hours", type=float, default=None,
                    help="train for this many hours in this session, then save a checkpoint and stop "
                         "(run the same command later to continue)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    device = pick_device(args.device)
    setup_backend(device)
    torch.manual_seed(0)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    ck = None if args.fresh else latest_checkpoint(run)
    st = load_checkpoint(ck) if ck else None
    if st:
        restore_args(args, st["extra"].get("args"))
    tok = load_tokenizer(args.base)

    from transformers import AutoModelForCausalLM

    print(f"[sft] loading {args.base} ...")
    hf = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    model = PretrainLM.from_hf(hf)
    model.config.max_seq_len = max(model.config.max_seq_len, args.seq_len)
    del hf
    engine = OffloadEngine(model, device, lr=args.lr, weight_decay=args.weight_decay,
                           betas=(0.9, 0.999), grad_ckpt=not args.no_grad_ckpt)
    del model

    extra = {"step": 0, "pos": 0, "epoch": 0}
    if st:
        engine.load_state_dict(st["engine"])
        extra.update(st["extra"])
        del st
        print(f"[sft] resumed from {ck.name} at step {extra['step']}")

    def export():
        print(f"[sft] exporting to {args.out}/ ...")
        engine.release_optimizer()
        export_hf(engine.master_model(), tok, Path(args.out), instruct=True,
                  meta={"name": "Klyce-1B-Instruct", "stage": "instruction-tuned", "base": args.base,
                        "steps": extra["step"], "system_prompt": DEFAULT_SYSTEM})
        print(f"[sft] saved {args.out}/  Try it: python chat.py --model {args.out}")

    if args.export_only:
        if not ck:
            sys.exit("no checkpoint to export")
        export()
        return

    extra["args"] = vars(args)
    ids, mask = build_sft_data(args, tok, run / "sft_cache")
    n = len(ids)
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(1, int(n * args.epochs) // (args.micro_batch * args.grad_accum))
    warmup = max(1, int(total_steps * args.warmup_frac))
    print(f"[sft] {n:,} blocks, {args.epochs} epoch(s) = {total_steps:,} steps")

    stop = {"now": False}

    def on_sigint(sig, frame):
        if stop["now"]:
            raise KeyboardInterrupt
        stop["now"] = True
        print("\n[sft] Ctrl+C: saving a checkpoint after this step")
    signal.signal(signal.SIGINT, on_sigint)

    def order_for(epoch):
        return np.random.default_rng(100 + epoch).permutation(n)

    order = order_for(extra["epoch"])

    def next_batch():
        nonlocal order
        if extra["pos"] + args.micro_batch > n:
            extra["epoch"] += 1
            extra["pos"] = 0
            order = order_for(extra["epoch"])
        idx = np.sort(order[extra["pos"]: extra["pos"] + args.micro_batch])
        extra["pos"] += args.micro_batch
        x = torch.from_numpy(np.asarray(ids[idx], dtype=np.int64))
        y = x.clone()
        y[~torch.from_numpy(np.asarray(mask[idx]))] = -100
        return x, y

    log = open(run / "log.jsonl", "a")
    t_start, last_save, done_start = time.time(), time.time(), extra["step"]
    smooth = None
    session_end = time.time() + args.hours * 3600 if args.hours else None
    if session_end:
        print(f"[sft] this session stops after {args.hours:g} h (around {time.strftime('%H:%M', time.localtime(session_end))})")
    while extra["step"] < total_steps and not stop["now"]:
        if session_end and time.time() >= session_end:
            print(f"[sft] {args.hours:g} h session finished")
            break
        t0 = time.time()
        tot = 0.0
        for _ in range(args.grad_accum):
            x, y = next_batch()
            loss = engine.loss(x, y)
            engine.backward(loss, args.grad_accum)
            tot += loss.item()
        # linear decay to 0 after warmup
        lr = lr_at(extra["step"], total_steps, args.lr, warmup, 1.0, 0.0) if extra["step"] >= warmup \
            else args.lr * (extra["step"] + 1) / warmup
        info = engine.step(lr)
        extra["step"] += 1
        lval = tot / args.grad_accum
        if math.isfinite(lval):
            smooth = lval if smooth is None else 0.95 * smooth + 0.05 * lval
        per_step = (time.time() - t_start) / max(1, extra["step"] - done_start)
        print(f"step {extra['step']:>5}/{total_steps} | loss {lval:.3f} (avg {smooth or float('nan'):.3f}) | "
              f"lr {lr:.2e} | {time.time() - t0:.0f}s/step | {tok_per_step / per_step:,.0f} tok/s | "
              f"ETA {fmt_time((total_steps - extra['step']) * per_step)}"
              + (" | SKIPPED (fp16 overflow)" if info["skipped"] else ""), flush=True)
        log.write(json.dumps({"step": extra["step"], "loss": lval, "lr": lr, "time": time.time()}) + "\n")
        log.flush()
        if time.time() - last_save > args.save_every_min * 60:
            save_checkpoint(run, engine, dict(extra))
            last_save = time.time()

    save_checkpoint(run, engine, dict(extra))
    if extra["step"] >= total_steps:
        export()
        print("[sft] done. Next: python convert_to_gguf.py")
    else:
        print("[sft] paused. Run the same command to continue, or --export-only to save now.")


if __name__ == "__main__":
    main()
