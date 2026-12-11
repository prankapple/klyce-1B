"""Step 2: pretrain Klyce-1B from scratch, then save it as a Hugging Face model in klyce-1B/.

  python train.py                       # train on data/train.bin, resume automatically
  python train.py --tokens 1B           # stop after 1B tokens (LR decays at the end)
  python train.py --export-only         # write klyce-1B/ from the latest checkpoint right now

Stop any time with Ctrl+C: a checkpoint is saved and the next run continues from it.
Checkpoints (about 12.5 GB each, the last 2 are kept) live in runs/klyce-1B/checkpoints/.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from klyce_core import (TEST_SHAPES, restore_args, BlockSampler, OffloadEngine, export_hf, fmt_time, human, latest_checkpoint,
                        load_checkpoint, load_tokenizer, lr_at, open_tokens, parse_count, pick_device,
                        save_checkpoint, setup_backend)
from pretrain.models import PretrainLM, TransformerConfig


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder made by prepare_data.py")
    ap.add_argument("--run", default="runs/klyce-1B", help="checkpoints + logs")
    ap.add_argument("--out", default="klyce-1B", help="final Hugging Face model folder")
    ap.add_argument("--shape", default="klyce-1B", choices=list(TEST_SHAPES),
                    help="model shape; the test shapes are for quick smoke tests")
    ap.add_argument("--tokens", default=None,
                    help="training budget in tokens (e.g. 1B). Default: one pass over train.bin")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=2, help="sequences per forward pass")
    ap.add_argument("--grad-accum", type=int, default=32,
                    help="micro-batches per optimizer step (2 x 32 x 2048 = 131k tokens per step)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--decay-frac", type=float, default=0.2, help="LR decays linearly over this last fraction")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="faster (~25%%) but needs more VRAM; try with --micro-batch 1")
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps")
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every-min", type=float, default=30.0, help="checkpoint interval in minutes")
    ap.add_argument("--keep", type=int, default=2, help="checkpoints to keep")
    ap.add_argument("--sample-prompt", default="The history of science")
    ap.add_argument("--hours", type=float, default=None,
                    help="train for this many hours in this session, then save a checkpoint and stop "
                         "(run the same command later to continue)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    return ap.parse_args()


def export(engine, tok, args, extra):
    print(f"[klyce] exporting Hugging Face model to {args.out}/ ...")
    engine.release_optimizer()
    model = engine.master_model()
    export_hf(model, tok, Path(args.out), instruct=False,
              meta={"name": "Klyce-1B", "stage": "base (pretrained)", "params": engine.numel, **extra})
    print(f"[klyce] saved {args.out}/  (load with transformers.AutoModelForCausalLM)")


def main():
    args = get_args()
    device = pick_device(args.device)
    setup_backend(device)
    torch.manual_seed(args.seed)
    data = Path(args.data)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(data / "tokenizer")

    cfg = TransformerConfig(**{**TEST_SHAPES[args.shape], "max_seq_len": args.seq_len})
    ck = None if args.fresh else latest_checkpoint(run)
    if ck:
        state = load_checkpoint(ck)
        cfg = TransformerConfig.from_dict(state["extra"]["model_config"])
        restore_args(args, state["extra"].get("args"))
    model = PretrainLM(cfg)
    print(f"[klyce] {args.shape}: {human(cfg.num_params())} params, dim={cfg.dim} layers={cfg.n_layers} "
          f"heads={cfg.n_heads}/{cfg.n_kv_heads} mlp={cfg.hidden_dim} ctx={cfg.max_seq_len}")
    print(f"[klyce] device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    engine = OffloadEngine(model, device, lr=args.lr, weight_decay=args.weight_decay,
                           grad_ckpt=not args.no_grad_ckpt)
    del model

    extra = {"step": 0, "tokens_seen": 0, "epoch": 0, "pos": 0, "model_config": cfg.to_dict(),
             "args": vars(args), "elapsed": 0.0}
    if ck:
        engine.load_state_dict(state["engine"])
        extra.update({k: v for k, v in state["extra"].items() if k not in ("args",)})
        extra["args"] = vars(args)
        del state
        print(f"[klyce] resumed from {ck.name}: step {extra['step']}, {human(extra['tokens_seen'])} tokens seen")

    if args.export_only:
        if not ck:
            sys.exit("no checkpoint found to export")
        export(engine, tok, args, {"tokens_seen": extra["tokens_seen"], "step": extra["step"]})
        return

    train_tokens = open_tokens(data / "train.bin")
    val_tokens = open_tokens(data / "val.bin") if (data / "val.bin").stat().st_size > 0 else None
    sampler = BlockSampler(train_tokens, args.seq_len, seed=args.seed)
    val = BlockSampler(val_tokens, args.seq_len) if val_tokens is not None and \
        len(val_tokens) > args.seq_len * 2 else None

    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    budget = parse_count(args.tokens) if args.tokens else sampler.n_blocks * args.seq_len
    total_steps = max(1, budget // tok_per_step)
    warmup = min(args.warmup_steps, max(1, total_steps // 10))
    print(f"[klyce] data: {human(len(train_tokens))} tokens | budget {human(budget)} tokens = {total_steps:,} steps "
          f"x {human(tok_per_step)} tokens ({args.micro_batch} x {args.grad_accum} x {args.seq_len})")
    if budget > len(train_tokens):
        print(f"[klyce] note: budget is {budget / len(train_tokens):.1f} passes over the data")

    log = open(run / "log.jsonl", "a")
    stop = {"now": False}

    def on_sigint(sig, frame):
        if stop["now"]:
            raise KeyboardInterrupt
        stop["now"] = True
        print("\n[klyce] Ctrl+C: finishing this step, saving a checkpoint, then exiting (press again to abort)")
    signal.signal(signal.SIGINT, on_sigint)

    order = sampler.order(extra["epoch"])
    last_save = time.time()
    t_start, seen_start = time.time(), extra["tokens_seen"]
    elapsed0 = extra.get("elapsed", 0.0)
    smooth = None

    def next_batch():
        nonlocal order
        if extra["pos"] + args.micro_batch > len(order):
            extra["epoch"] += 1
            extra["pos"] = 0
            order = sampler.order(extra["epoch"])
        idx = order[extra["pos"]: extra["pos"] + args.micro_batch]
        extra["pos"] += args.micro_batch
        return sampler.batch(idx)

    @torch.no_grad()
    def evaluate():
        if val is None:
            return None
        engine.model.eval()
        losses = []
        for i in range(min(args.eval_batches, val.n_blocks // args.micro_batch)):
            x = val.batch(np.arange(i * args.micro_batch, (i + 1) * args.micro_batch))
            losses.append(float(engine.loss(x, x)))
        engine.model.train()
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def sample():
        ids = torch.tensor([[tok.bos_token_id] + tok.encode(args.sample_prompt, add_special_tokens=False)],
                           device=device)
        out = engine.model.generate(ids, max_new_tokens=48, temperature=0.8, top_k=50, top_p=0.95,
                                    eos_token_id=tok.convert_tokens_to_ids("<eos>"))
        engine.model.train()
        return tok.decode(out[0, 1:].tolist(), skip_special_tokens=True)

    def checkpoint():
        extra["elapsed"] = elapsed0 + time.time() - t_start
        p = save_checkpoint(run, engine, dict(extra), keep=args.keep)
        print(f"[klyce] checkpoint saved: {p}")

    print("[klyce] training ... (Ctrl+C to pause safely)")
    session_end = time.time() + args.hours * 3600 if args.hours else None
    if session_end:
        print(f"[klyce] this session stops after {args.hours:g} h (around {time.strftime('%H:%M', time.localtime(session_end))})")
    while extra["step"] < total_steps and not stop["now"]:
        if session_end and time.time() >= session_end:
            print(f"[klyce] {args.hours:g} h session finished")
            break
        t0 = time.time()
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x = next_batch()
            loss = engine.loss(x, x)
            engine.backward(loss, args.grad_accum)
            loss_sum += loss.item()
        lr = lr_at(extra["step"], total_steps, args.lr, warmup, args.decay_frac, args.min_lr_ratio)
        info = engine.step(lr)
        extra["step"] += 1
        extra["tokens_seen"] += tok_per_step
        lval = loss_sum / args.grad_accum
        if math.isfinite(lval):
            smooth = lval if smooth is None else 0.95 * smooth + 0.05 * lval
        dt = time.time() - t0
        rate = (extra["tokens_seen"] - seen_start) / max(1e-9, time.time() - t_start)
        eta = (total_steps - extra["step"]) * tok_per_step / max(rate, 1e-9)
        mem = f" vram {torch.cuda.max_memory_allocated(device) / 2**30:.1f}G" if device.type == "cuda" else ""
        print(f"step {extra['step']:>6}/{total_steps} | loss {lval:.3f} (avg {smooth or float('nan'):.3f}) | "
              f"lr {lr:.2e} | gnorm {info['grad_norm']:.2f} | {rate:,.0f} tok/s | {dt:.0f}s/step | "
              f"seen {human(extra['tokens_seen'])} | ETA {fmt_time(eta)}{mem}"
              + (" | SKIPPED (fp16 overflow, lowering loss scale)" if info["skipped"] else ""), flush=True)
        rec = {"step": extra["step"], "loss": lval, "lr": lr, "tokens": extra["tokens_seen"],
               "tok_s": rate, "grad_norm": info["grad_norm"], "scale": info["scale"], "time": time.time()}
        if args.eval_every and extra["step"] % args.eval_every == 0:
            ev = evaluate()
            if ev is not None:
                rec["val_loss"] = ev
                print(f"[eval] step {extra['step']}: val loss {ev:.3f} (ppl {math.exp(min(ev, 20)):.1f})")
            print(f"[sample] {sample()!r}")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if time.time() - last_save > args.save_every_min * 60:
            checkpoint()
            last_save = time.time()

    checkpoint()
    if extra["step"] >= total_steps:
        ev = evaluate()
        if ev is not None:
            print(f"[eval] final val loss {ev:.3f}")
        export(engine, tok, args, {"tokens_seen": extra["tokens_seen"], "step": extra["step"],
                                   "final_val_loss": ev})
        print("[klyce] pretraining finished. Next: python finetune.py")
    else:
        print("[klyce] paused. Run the same command to continue, or --export-only to save klyce-1B/ now.")


if __name__ == "__main__":
    main()
