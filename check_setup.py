"""Step 0: check your PC, and measure how fast Klyce-1B really trains on it.

  python check_setup.py               # versions, GPU, RAM, disk, fp16/fp32 matmul speed
  python check_setup.py --train-test  # also builds the real 1B model and runs 3 optimizer steps,
                                      # then prints *your* tokens/s and how long each budget takes
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time


def ram_gb():
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / 2**30, vm.available / 2**30
    except ImportError:
        return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-test", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--accum", type=int, default=4)
    args = ap.parse_args()

    ok = True
    print(f"python      : {sys.version.split()[0]}")
    import torch

    print(f"torch       : {torch.__version__} (CUDA build {torch.version.cuda})")
    try:
        import pretrain
        import transformers

        print(f"pretrain    : {pretrain.__version__}   transformers: {transformers.__version__}")
    except ImportError as e:
        print(f"MISSING     : {e}. Run: pip install -r requirements.txt"); ok = False
    tot, avail = ram_gb()
    if tot:
        print(f"RAM         : {tot:.1f} GB total, {avail:.1f} GB free"
              + ("   <- training needs ~16 GB free, close other programs" if avail < 16 else ""))
    free = shutil.disk_usage(".").free / 2**30
    print(f"disk (here) : {free:.0f} GB free" + ("   <- want 100+ GB" if free < 100 else ""))

    if not torch.cuda.is_available():
        print("\nCUDA GPU    : NOT AVAILABLE. Install the CUDA build of PyTorch (see README, step 1).")
        sys.exit(1)
    p = torch.cuda.get_device_properties(0)
    cc = f"{p.major}.{p.minor}"
    print(f"GPU         : {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {cc}")
    if p.major < 7:
        print("              Pascal-class GPU: no bf16, no tensor cores, no FlashAttention.\n"
              "              Klyce trains in fp16 weights + fp32 master weights in RAM, which works here.")
        arches = torch.cuda.get_arch_list()
        if not any(a in arches for a in ("sm_60", "sm_61", "compute_60", "compute_61")):
            print(f"  !! this PyTorch build has no Pascal kernels ({arches}).\n"
                  "     Install torch 2.14 with CUDA 12.6 (README step 1).")
            ok = False
    try:
        a = torch.randn(4096, 4096, device="cuda")
        for dt, name in ((torch.float32, "fp32"), (torch.float16, "fp16")):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            x = a.to(dt)
            for _ in range(3):
                x @ x
            torch.cuda.synchronize()
            t = time.time(); n = 20
            for _ in range(n):
                x @ x
            torch.cuda.synchronize()
            tf = 2 * 4096 ** 3 * n / (time.time() - t) / 1e12
            print(f"matmul {name} : {tf:.1f} TFLOPS")
    except RuntimeError as e:
        print(f"  !! CUDA kernel test failed: {e}")
        ok = False

    if args.train_test and ok:
        from klyce_core import KLYCE_1B, OffloadEngine, fmt_time, setup_backend
        from pretrain.models import PretrainLM, TransformerConfig

        dev = torch.device("cuda")
        setup_backend(dev)
        print("\n[test] building Klyce-1B (needs ~16 GB RAM) ...")
        model = PretrainLM(TransformerConfig(**KLYCE_1B))
        eng = OffloadEngine(model, dev, lr=1e-4, grad_ckpt=not args.no_grad_ckpt)
        del model
        B, L = args.micro_batch, args.seq_len
        times = []
        for step in range(3):
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(args.accum):
                x = torch.randint(0, 32000, (B, L))
                loss = eng.loss(x, x)
                eng.backward(loss, args.accum)
            t_fb = time.time() - t
            info = eng.step(1e-4)
            torch.cuda.synchronize()
            times.append((t_fb, time.time() - t - t_fb))
            print(f"[test] step {step + 1}: loss {float(loss):.2f}, fwd+bwd {t_fb:.1f}s, "
                  f"optimizer (CPU) {times[-1][1]:.1f}s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
                  + (" (skipped: fp16 overflow, normal at the start)" if info["skipped"] else ""))
        fb = sum(t[0] for t in times[1:]) / 2
        opt = sum(t[1] for t in times[1:]) / 2
        tok_s = B * L * args.accum / fb
        # train.py default: 32 micro-batches per optimizer step
        real = B * L * 32 / (fb / args.accum * 32 + opt)
        print(f"\n[test] GPU speed: {tok_s:,.0f} tokens/s; with the default 32-step accumulation ~{real:,.0f} tokens/s")
        print("[test] estimated wall-clock time for Klyce-1B pretraining on this PC:")
        for toks in (0.1e9, 0.5e9, 1e9, 2e9, 5e9, 20.8e9):
            label = f"{toks / 1e9:g}B tokens" + ("  (Chinchilla-optimal for 1B)" if toks > 20e9 else "")
            print(f"        {label:<38} {fmt_time(toks / real)}")
    print("\nall good" if ok else "\nfix the items marked !! above")


if __name__ == "__main__":
    main()
