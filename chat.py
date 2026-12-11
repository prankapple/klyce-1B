"""Talk to Klyce.

  python chat.py                                   # klyce-1B-instruct (chat mode)
  python chat.py --model klyce-1B                  # base model: it continues your text
  python chat.py --model gguf/klyce-1B-instruct-Q8_0.gguf   # run a GGUF (needs llama-cpp-python)

Chat commands:  /reset  clear the conversation   /system <text>  set the system prompt   /exit
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from klyce_core import DEFAULT_SYSTEM


def run_gguf(args):
    try:
        from llama_cpp import Llama
    except ImportError:
        sys.exit("GGUF chat needs llama-cpp-python (pip install llama-cpp-python), "
                 "or use llama.cpp directly: llama-cli -m <file.gguf> -cnv")
    llm = Llama(model_path=args.model, n_ctx=2048, n_gpu_layers=-1 if args.device != "cpu" else 0, verbose=False)
    chat_mode = "instruct" in Path(args.model).name.lower() and not args.complete
    msgs = [{"role": "system", "content": args.system}]
    while True:
        try:
            text = input("\nyou> " if chat_mode else "\nprompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text == "/exit":
            return
        if text == "/reset":
            msgs = msgs[:1]; print("(conversation cleared)"); continue
        if text.startswith("/system "):
            msgs = [{"role": "system", "content": text[8:]}]; print("(system prompt set)"); continue
        print("klyce> " if chat_mode else "", end="", flush=True)
        reply = ""
        if chat_mode:
            msgs.append({"role": "user", "content": text})
            stream = llm.create_chat_completion(msgs, max_tokens=args.max_new_tokens, temperature=args.temperature,
                                                top_p=args.top_p, repeat_penalty=args.repetition_penalty, stream=True)
            for ch in stream:
                piece = ch["choices"][0]["delta"].get("content", "")
                reply += piece
                print(piece, end="", flush=True)
            msgs.append({"role": "assistant", "content": reply})
        else:
            print(text, end="", flush=True)
            for ch in llm(text, max_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                          repeat_penalty=args.repetition_penalty, stream=True):
                print(ch["choices"][0]["text"], end="", flush=True)
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="klyce-1B-instruct", help="HF folder or .gguf file")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--complete", action="store_true", help="plain text completion even for the instruct model")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.model.endswith(".gguf"):
        return run_gguf(args)

    import torch
    from transformers import AutoModelForCausalLM, TextIteratorStreamer

    from klyce_core import load_tokenizer, pick_device

    device = pick_device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if not Path(args.model).is_dir():
        sys.exit(f"{args.model} not found. Train it first (train.py / finetune.py) or pass --model.")
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    chat_mode = bool(getattr(tok, "chat_template", None)) and not args.complete
    print(f"Klyce loaded from {args.model} on {device} ({'chat' if chat_mode else 'text completion'} mode). "
          "/exit to quit" + (", /reset, /system <text>" if chat_mode else ""))

    msgs = [{"role": "system", "content": args.system}]
    eos = model.generation_config.eos_token_id
    while True:
        try:
            text = input("\nyou> " if chat_mode else "\nprompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text == "/exit":
            return
        if text == "/reset":
            msgs = msgs[:1]; print("(conversation cleared)"); continue
        if text.startswith("/system "):
            msgs = [{"role": "system", "content": text[8:]}]; print("(system prompt set)"); continue
        if chat_mode:
            msgs.append({"role": "user", "content": text})
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            # keep the last ~1500 tokens of history so the 2048 context is never exceeded
            while len(tok(prompt, add_special_tokens=False)["input_ids"]) > 2048 - args.max_new_tokens \
                    and len(msgs) > 2:
                msgs.pop(1)
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt = text
        ids = [tok.bos_token_id] + tok(prompt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([ids[-(2048 - args.max_new_tokens):]], device=device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens,
                  do_sample=args.temperature > 0, temperature=max(args.temperature, 1e-5), top_p=args.top_p,
                  repetition_penalty=args.repetition_penalty, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                  streamer=streamer)
        th = threading.Thread(target=model.generate, kwargs=kw)
        th.start()
        print("klyce> " if chat_mode else text, end="", flush=True)
        reply = ""
        for piece in streamer:
            reply += piece
            print(piece, end="", flush=True)
        th.join()
        print()
        if chat_mode:
            msgs.append({"role": "assistant", "content": reply.strip()})


if __name__ == "__main__":
    main()
