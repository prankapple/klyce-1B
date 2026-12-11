"""Step 4: convert klyce-1B and klyce-1B-instruct to GGUF (for llama.cpp, LM Studio, Ollama, ...).

  python convert_to_gguf.py                      # both models -> gguf/*.gguf  (F16 + Q8_0, + Q4_K_M if possible)
  python convert_to_gguf.py --models klyce-1B-instruct --types f16
  python convert_to_gguf.py --quantize-bin "C:/llama.cpp/llama-quantize.exe"   # for Q4_K_M / Q5_K_M

How it works: llama.cpp's own converter (convert_hf_to_gguf.py) is used, so the GGUF embeds the
tokenizer and the chat template and runs anywhere llama.cpp runs. The first run clones llama.cpp
into ./llama.cpp (needs git). Klyce has its own byte-level BPE tokenizer, which llama.cpp does not
know by hash; it uses the standard GPT-2 pre-tokenizer rules, so we tell the converter that.

K-quants (Q4_K_M, Q5_K_M) need the llama-quantize program: download a llama.cpp release
(https://github.com/ggml-org/llama.cpp/releases) and pass --quantize-bin, or put it on PATH.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PATCH = r"""
import sys, importlib
llama = sys.argv.pop(1)
sys.path.insert(0, llama)
mod = importlib.import_module("convert_hf_to_gguf")
def klyce_pre(self, tokenizer):
    return "gpt-2"   # Klyce: byte-level BPE with the GPT-2 pre-tokenizer regex
patched = 0
for modname in ("conversion.base", "convert_hf_to_gguf"):
    try:
        m = importlib.import_module(modname)
    except ImportError:
        continue
    for obj in list(vars(m).values()):
        if isinstance(obj, type) and "get_vocab_base_pre" in vars(obj):
            setattr(obj, "get_vocab_base_pre", klyce_pre)
            patched += 1
if not patched:
    print("warning: could not find get_vocab_base_pre to patch", file=sys.stderr)
mod.main()
"""


def ensure_llama_cpp(path: Path, ref: str | None) -> Path:
    if (path / "convert_hf_to_gguf.py").exists():
        return path
    if not shutil.which("git"):
        sys.exit("git is needed to fetch llama.cpp (https://git-scm.com), or clone it yourself and pass --llama-cpp")
    print(f"[gguf] cloning llama.cpp into {path} ...")
    subprocess.check_call(["git", "clone", "--depth", "1"] + (["--branch", ref] if ref else []) +
                          ["https://github.com/ggml-org/llama.cpp", str(path)])
    return path


def find_quantize(arg: str | None, llama: Path) -> str | None:
    cands = [arg] if arg else []
    cands += [shutil.which("llama-quantize"), shutil.which("llama-quantize.exe")]
    for sub in ("build/bin", "build/bin/Release", "."):
        cands += [str(llama / sub / "llama-quantize"), str(llama / sub / "llama-quantize.exe")]
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["klyce-1B", "klyce-1B-instruct"])
    ap.add_argument("--out", default="gguf")
    ap.add_argument("--types", nargs="+", default=["f16", "q8_0"],
                    help="written directly by the converter: f32 f16 bf16 q8_0")
    ap.add_argument("--kquants", nargs="*", default=["Q4_K_M"],
                    help="made with llama-quantize from the F16 file, if it is available (e.g. Q4_K_M Q5_K_M Q6_K)")
    ap.add_argument("--llama-cpp", default="llama.cpp", help="llama.cpp checkout (cloned if missing)")
    ap.add_argument("--llama-cpp-ref", default=None, help="git tag/branch to clone, e.g. a release tag like b7400")
    ap.add_argument("--quantize-bin", default=None, help="path to llama-quantize(.exe)")
    args = ap.parse_args()

    llama = ensure_llama_cpp(Path(args.llama_cpp).resolve(), args.llama_cpp_ref)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    qbin = find_quantize(args.quantize_bin, llama)
    types = list(dict.fromkeys(args.types + (["f16"] if args.kquants else [])))
    made = []
    for name in args.models:
        src = Path(name)
        if not (src / "config.json").exists():
            print(f"[gguf] skipping {name}: folder not found (train it first)")
            continue
        base = src.name
        for t in types:
            dst = out / f"{base}-{t.upper()}.gguf"
            print(f"[gguf] {src} -> {dst}")
            env = dict(os.environ)
            subprocess.check_call([sys.executable, "-c", PATCH, str(llama), str(src), "--outfile", str(dst),
                                   "--outtype", t, "--model-name", base], env=env)
            made.append(dst)
        f16 = out / f"{base}-F16.gguf"
        for q in args.kquants or []:
            if not qbin:
                print(f"[gguf] {q}: llama-quantize not found, skipped (see --quantize-bin)")
                continue
            dst = out / f"{base}-{q.upper()}.gguf"
            print(f"[gguf] quantizing {f16.name} -> {dst.name}")
            subprocess.check_call([qbin, str(f16), str(dst), q])
            made.append(dst)
        if "f16" not in [t.lower() for t in args.types] and f16.exists():
            f16.unlink()
            made.remove(f16)
    print("\n[gguf] done:")
    for m in made:
        print(f"  {m}  ({m.stat().st_size / 2**30:.2f} GB)")
    if made:
        print("\nRun one with llama.cpp:   llama-cli -m " + str(made[-1]) + " -cnv"
              "\nor with this kit:          python chat.py --model " + str(made[-1]))


if __name__ == "__main__":
    main()
