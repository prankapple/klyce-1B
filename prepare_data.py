"""Step 1: download text, train the Klyce tokenizer, and tokenize the corpus to disk.

Examples
--------
  # default: ~2B tokens of FineWeb-Edu (English educational web text), streamed from the Hub
  python prepare_data.py

  # more tokens, plus your own .txt/.md/.jsonl files
  python prepare_data.py --tokens 5B --local my_texts/

  # several Hub datasets mixed document by document (spec = repo[:config][@split][#text_field])
  python prepare_data.py --dataset "HuggingFaceFW/fineweb-edu:sample-10BT#text" \
                         --dataset "wikimedia/wikipedia:20231101.en#text"

Output (in --out, default data/):
  tokenizer/   the Klyce tokenizer (32,000 tokens, byte-level BPE)
  train.bin    uint16 token ids, every document wrapped as <bos> ... <eos>
  val.bin      a small held-out slice for validation loss
  progress.json  lets you stop (Ctrl+C) and run the same command again to continue
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from klyce_core import VOCAB_SIZE, build_tokenizer, human, load_tokenizer, parse_count

DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu:sample-10BT#text"


def doc_stream(args):
    from pretrain.data import iter_documents

    sources = [f"hf:{d}" if not d.startswith("hf:") else d for d in (args.dataset or [])]
    sources += list(args.local or [])
    if not sources:
        sources = [f"hf:{DEFAULT_DATASET}"]
    iters = [iter_documents(s) for s in sources]
    # round-robin mix, so every dataset shows up from the start
    while iters:
        for it in list(iters):
            try:
                yield from split_long(next(it))
            except StopIteration:
                iters.remove(it)


def split_long(doc: str, limit: int = 50_000):
    """Big local files (a whole book in one .txt) are cut at paragraph breaks into ~50k-char documents."""
    if len(doc) <= limit:
        yield doc
        return
    buf, size = [], 0
    for para in doc.split("\n\n"):
        buf.append(para)
        size += len(para) + 2
        if size >= limit:
            yield "\n\n".join(buf)
            buf, size = [], 0
    if buf:
        yield "\n\n".join(buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", help=f"Hub dataset spec (repeatable). Default: {DEFAULT_DATASET}")
    ap.add_argument("--local", action="append", help="local file or folder (.txt .md .jsonl .json .csv), repeatable")
    ap.add_argument("--tokens", default="2B", help="how many training tokens to write (default 2B = ~4 GB on disk)")
    ap.add_argument("--val-tokens", default="5M", help="held-out tokens for validation")
    ap.add_argument("--tokenizer-docs", type=int, default=200_000,
                    help="documents used to train the tokenizer (default 200k, ~2-4 GB RAM)")
    ap.add_argument("--tokenizer", default=None,
                    help="reuse an existing Klyce tokenizer folder instead of training one")
    ap.add_argument("--out", default="data")
    ap.add_argument("--batch-docs", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_dir = out / "tokenizer"
    target, val_target = parse_count(args.tokens), parse_count(args.val_tokens)

    # 1) tokenizer ---------------------------------------------------------------------
    if args.tokenizer:
        tok = load_tokenizer(args.tokenizer)
        if Path(args.tokenizer).resolve() != tok_dir.resolve():
            tok.save_pretrained(str(tok_dir))
    elif (tok_dir / "tokenizer.json").exists():
        tok = load_tokenizer(tok_dir)
        print(f"[data] using existing tokenizer in {tok_dir}")
    else:
        print(f"[data] training the tokenizer on {args.tokenizer_docs:,} documents ...")
        docs = list(itertools.islice(doc_stream(args), args.tokenizer_docs))
        build_tokenizer(docs, tok_dir)
        del docs
        tok = load_tokenizer(tok_dir)
        print(f"[data] tokenizer saved to {tok_dir} ({len(tok):,} tokens)")
    if len(tok) != VOCAB_SIZE:
        sys.exit(f"tokenizer has {len(tok)} tokens, Klyce expects {VOCAB_SIZE}")
    bos, eos = tok.bos_token_id, tok.convert_tokens_to_ids("<eos>")

    # 2) tokenize ----------------------------------------------------------------------
    prog_path = out / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"docs": 0, "train": 0, "val": 0}
    if prog["train"] >= target:
        print(f"[data] done already: {human(prog['train'])} train tokens in {out/'train.bin'}")
        return
    # truncate files to the last committed size (safe after a crash)
    for name in ("train", "val"):
        f = out / f"{name}.bin"
        f.touch()
        with open(f, "r+b") as fh:
            fh.truncate(prog[name] * 2)
    ftrain, fval = open(out / "train.bin", "ab"), open(out / "val.bin", "ab")
    fast = tok._tokenizer if hasattr(tok, "_tokenizer") else tok.backend_tokenizer

    stream = doc_stream(args)
    if prog["docs"]:
        print(f"[data] resuming: skipping {prog['docs']:,} documents already done ...")
        stream = itertools.islice(stream, prog["docs"], None)

    from tqdm.auto import tqdm

    bar = tqdm(total=target, initial=prog["train"], unit="tok", unit_scale=True, desc="tokenizing")
    t0, batch_no = time.time(), 0
    try:
        while prog["train"] < target:
            docs = list(itertools.islice(stream, args.batch_docs))
            if not docs:
                print("\n[data] the sources ran out of documents before --tokens was reached")
                break
            encs = fast.encode_batch(docs, add_special_tokens=False)
            tr, va = [], []
            for i, e in enumerate(encs):
                a = np.asarray([bos] + e.ids + [eos], dtype=np.uint16)
                # every 50th document goes to the validation set until it is full
                (va if (prog["docs"] + i) % 50 == 7 and prog["val"] < val_target else tr).append(a)
            if va:
                arr = np.concatenate(va)
                fval.write(arr.tobytes())
                prog["val"] += len(arr)
            if tr:
                arr = np.concatenate(tr)[: target - prog["train"]]
                ftrain.write(arr.tobytes())
                prog["train"] += len(arr)
                bar.update(len(arr))
            prog["docs"] += len(docs)
            batch_no += 1
            if batch_no % 10 == 0:
                ftrain.flush(); fval.flush()
                prog_path.write_text(json.dumps(prog))
    except KeyboardInterrupt:
        print("\n[data] stopped; run the same command again to continue")
    finally:
        ftrain.close(); fval.close()
        prog_path.write_text(json.dumps(prog))
        bar.close()

    gb = prog["train"] * 2 / 1e9
    print(f"[data] train.bin: {human(prog['train'])} tokens ({gb:.1f} GB), val.bin: {human(prog['val'])} tokens,"
          f" {prog['docs']:,} documents, {time.time() - t0:.0f}s")
    try:
        from pretrain import check_data

        print(check_data(prog["train"], 1_040_000_000).summary())
    except Exception:
        pass


if __name__ == "__main__":
    main()
