"""Shared pieces of the Klyce training kit.

Klyce is a ~1.04B-parameter Llama-style model built with the `pretrain` library
(https://pypi.org/project/pretrain/). This module holds:

* the model shape and the chat format,
* the tokenizer builder (byte-level BPE, 32k vocab, trained with pretrain.train_bpe_tokenizer),
* ``OffloadEngine``: fp16 weights on the GPU, fp32 master weights + AdamW state in system RAM.
  This is what lets a 1B model *fully* train on an 8 GB Pascal card (GTX 1070 Ti) that has
  no bf16 and no flash-attention,
* checkpoint save/load, the learning-rate schedule, and the Hugging Face export.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pretrain.models import PretrainLM, TransformerConfig

# --------------------------------------------------------------------------------------
# Model shape
# --------------------------------------------------------------------------------------
VOCAB_SIZE = 32000
KLYCE_1B = dict(
    vocab_size=VOCAB_SIZE, dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, hidden_dim=8192,
    max_seq_len=2048, rope_theta=10000.0, norm_eps=1e-5, tie_embeddings=True,
)
# Small shapes for smoke tests (same code path, minutes instead of months).
TEST_SHAPES = {
    "klyce-1B": KLYCE_1B,
    "klyce-test-25M": dict(KLYCE_1B, dim=384, n_layers=6, n_heads=6, n_kv_heads=2, hidden_dim=1024),
    "klyce-test-tiny": dict(KLYCE_1B, dim=128, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=256),
}

# --------------------------------------------------------------------------------------
# Tokenizer + chat format (ChatML)
# --------------------------------------------------------------------------------------
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
DEFAULT_SYSTEM = "You are Klyce, a helpful AI assistant."
CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' %}"
    "{{- '<|im_start|>system\\n" + DEFAULT_SYSTEM + "<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)


def build_tokenizer(texts: Iterable[str], save_to: Path):
    """Train Klyce's byte-level BPE tokenizer with the pretrain library and add the chat tokens.

    Vocab: 31,998 BPE tokens (incl. <pad> <bos> <eos> <unk>) + <|im_start|> <|im_end|> = 32,000.
    """
    from pretrain import train_bpe_tokenizer

    tok = train_bpe_tokenizer(texts, vocab_size=VOCAB_SIZE - 2)
    tok.add_special_tokens({"additional_special_tokens": [IM_START, IM_END]})
    assert len(tok) == VOCAB_SIZE, len(tok)
    tok.model_max_length = KLYCE_1B["max_seq_len"]
    save_tokenizer(tok, save_to)
    return tok


def save_tokenizer(tok, path: Path, instruct: bool = False):
    """Save the tokenizer. The instruct model gets the chat template and stops on <|im_end|>."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if instruct:
        tok.chat_template = CHAT_TEMPLATE
        tok.eos_token = IM_END
    from tokenizers import processors

    bos = "<bos>"
    bos_id = tok.convert_tokens_to_ids(bos)
    # <bos> in front when add_special_tokens=True (HF) -- llama.cpp reads this as add_bos_token=true
    tok.backend_tokenizer.post_processor = processors.Sequence([
        processors.ByteLevel(trim_offsets=False),
        processors.TemplateProcessing(single=f"{bos} $A", pair=f"{bos} $A {bos} $B:1",
                                      special_tokens=[(bos, bos_id)]),
    ])
    tok.save_pretrained(str(path))
    # llama.cpp reads these flags from tokenizer_config.json: put <bos> in front of every prompt,
    # never append an <eos> to the prompt. Our scripts add <bos> themselves the same way.
    cfg_path = path / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"  # loads in transformers 4.x and 5.x
    cfg["add_bos_token"] = True
    cfg["add_eos_token"] = False
    if instruct:
        cfg["chat_template"] = CHAT_TEMPLATE
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    return tok


def encode_chat(tok, messages: List[Dict[str, str]], max_len: int):
    """Tokenize a conversation; return (ids, train_mask). Only assistant replies (+ <|im_end|>) are trained."""
    if not messages or messages[0]["role"] != "system":
        messages = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
    text, spans = "", []
    for m in messages:
        head = f"{IM_START}{m['role']}\n"
        body = f"{m['content']}{IM_END}"
        text += head
        if m["role"] == "assistant":
            spans.append((len(text), len(text) + len(body)))
        text += body + "\n"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [tok.bos_token_id] + list(enc["input_ids"])
    mask = [False]
    for (s, e) in enc["offset_mapping"]:
        mask.append(any(a <= s < b for a, b in spans))
    return ids[:max_len], mask[:max_len]


# --------------------------------------------------------------------------------------
# Hardware helpers
# --------------------------------------------------------------------------------------
def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_backend(device: torch.device):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if device.type == "cuda":
        # Pascal has no tensor cores and very slow native fp16 math: make sure cuBLAS
        # accumulates fp16 matmuls in fp32 (faster *and* more accurate on GTX 10xx).
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cudnn.benchmark = True


def human(n: float) -> str:
    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000:
            return f"{n:.1f}{unit}" if unit else f"{n:.0f}"
        n /= 1000
    return f"{n:.1f}P"


def parse_count(s) -> int:
    if isinstance(s, (int, float)):
        return int(s)
    s = str(s).strip().upper().replace("_", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "G": 1e9, "T": 1e12}
    if s and s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(float(s))


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    d, sec = divmod(sec, 86400)
    h, sec = divmod(sec, 3600)
    m, _ = divmod(sec, 60)
    return f"{d}d {h:02d}h {m:02d}m" if d else f"{h}h {m:02d}m"


# --------------------------------------------------------------------------------------
# Loss: forward through pretrain's PretrainLM, with a chunked cross-entropy so the
# 32k-vocab logits never sit in VRAM all at once.
# --------------------------------------------------------------------------------------
def _ce_sum(h, w, y):
    return F.cross_entropy((h @ w.t()).float(), y, ignore_index=-100, reduction="sum")


def lm_loss(model: PretrainLM, input_ids: torch.Tensor, labels: torch.Tensor,
            grad_ckpt: bool = True, chunk_tokens: int = 2048) -> torch.Tensor:
    b, t = input_ids.shape
    x = model.embed_tokens(input_ids)
    cos, sin = model._rope_for(0, t, x.device, x.dtype)
    for layer in model.layers:
        if grad_ckpt and model.training:
            x, _ = checkpoint(layer, x, cos, sin, None, None, use_reentrant=False)
        else:
            x, _ = layer(x, cos, sin, None, None)
    x = model.norm(x)
    h = x[:, :-1].reshape(-1, x.size(-1))
    y = labels[:, 1:].reshape(-1)
    n = (y != -100).sum().clamp(min=1)
    w = model.lm_head.weight
    total = x.new_zeros((), dtype=torch.float32)
    for i in range(0, h.size(0), chunk_tokens):
        hs, ys = h[i:i + chunk_tokens], y[i:i + chunk_tokens]
        if model.training:
            total = total + checkpoint(_ce_sum, hs, w, ys, use_reentrant=False)
        else:
            total = total + _ce_sum(hs, w, ys)
    return total / n


# --------------------------------------------------------------------------------------
# Learning-rate schedule: warmup -> constant -> linear decay ("WSD").
# Because the LR stays flat until the last `decay_frac` of training, you can stop early,
# or raise --tokens and keep going, without wasting the run.
# --------------------------------------------------------------------------------------
def lr_at(step: int, total: int, peak: float, warmup: int, decay_frac: float, min_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return peak
    p = min(1.0, (step - decay_start) / max(1, total - decay_start))
    return peak * (1 - (1 - min_ratio) * p)


# --------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------
class OffloadEngine:
    """Mixed-precision training with the optimizer in system RAM (ZeRO-Offload style).

    GPU  : fp16 weights (2.1 GB) + fp16 grads (2.1 GB) + activations.
    RAM  : fp32 master weights + AdamW exp_avg + exp_avg_sq (3 x 4.2 GB) + fp16 staging (2.1 GB).
    Every optimizer step copies grads GPU->RAM, runs AdamW on the CPU, copies fp16 weights back.
    With large gradient accumulation the step is a few seconds out of several minutes.
    Dynamic loss scaling keeps fp16 gradients from underflowing/overflowing.
    """

    def __init__(self, model: PretrainLM, device: torch.device, lr: float, weight_decay: float = 0.1,
                 betas=(0.9, 0.95), eps: float = 1e-8, max_grad_norm: float = 1.0,
                 grad_ckpt: bool = True, init_scale: float = 2.0 ** 14, pin: bool = True,
                 half: Optional[bool] = None):
        self.device = device
        self.half = device.type == "cuda" if half is None else half
        self.dtype = torch.float16 if self.half else torch.float32
        self.lr, self.wd, self.betas, self.eps = lr, weight_decay, betas, eps
        self.max_grad_norm = max_grad_norm
        self.grad_ckpt = grad_ckpt
        self.step_count = 0
        self.scale = init_scale if self.half else 1.0
        self.good_steps = 0
        self.skipped = 0

        model = model.float().cpu()
        seen, self.params, self.names = set(), [], []
        for name, p in model.named_parameters():  # tied embedding/lm_head counted once
            if id(p) in seen:
                continue
            seen.add(id(p))
            self.params.append(p)
            self.names.append(name)
        self.numel = sum(p.numel() for p in self.params)
        self.offsets, off = [], 0
        for p in self.params:
            self.offsets.append((off, off + p.numel()))
            off += p.numel()
        # RAM peak is kept low on purpose: fp32 model -> master copy -> move model to the GPU in
        # fp16 (frees the fp32 copy) -> only then allocate the AdamW state and staging buffer.
        self.master = torch.empty(self.numel, dtype=torch.float32)
        for p, (a, b) in zip(self.params, self.offsets):
            self.master[a:b].copy_(p.data.reshape(-1))
        self.decay = [p.ndim >= 2 for p in self.params]
        self.params = []
        self.model = model.to(self.dtype).to(device)
        seen = set()
        for _, p in self.model.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                self.params.append(p)
        self.exp_avg = torch.zeros(self.numel, dtype=torch.float32)
        self.exp_avg_sq = torch.zeros(self.numel, dtype=torch.float32)
        try:
            self.staging = torch.empty(self.numel, dtype=self.dtype, pin_memory=pin and device.type == "cuda")
        except RuntimeError:
            self.staging = torch.empty(self.numel, dtype=self.dtype)
        self.model.train()

    # -- forward / backward ----------------------------------------------------------
    def loss(self, input_ids, labels) -> torch.Tensor:
        return lm_loss(self.model, input_ids.to(self.device, non_blocking=True),
                       labels.to(self.device, non_blocking=True), grad_ckpt=self.grad_ckpt)

    def backward(self, loss: torch.Tensor, grad_accum: int):
        (loss * (self.scale / grad_accum)).backward()

    # -- optimizer step ----------------------------------------------------------------
    @torch.no_grad()
    def step(self, lr: float) -> Dict[str, float]:
        grads = [p.grad for p in self.params]
        sq = torch.zeros((), device=self.device, dtype=torch.float32)
        for g in grads:
            if g is not None:
                sq += torch.linalg.vector_norm(g, dtype=torch.float32) ** 2
        norm = float(sq.sqrt()) / self.scale
        if not math.isfinite(norm):
            self.zero_grad()
            self.skipped += 1
            self.scale = max(1.0, self.scale / 2)
            self.good_steps = 0
            return {"skipped": 1, "grad_norm": float("nan"), "scale": self.scale}
        for g, (a, b) in zip(grads, self.offsets):
            if g is None:
                self.staging[a:b].zero_()
            else:
                self.staging[a:b].copy_(g.reshape(-1), non_blocking=True)
        self._sync()
        self.zero_grad()

        clip = min(1.0, self.max_grad_norm / (norm + 1e-6)) if self.max_grad_norm else 1.0
        gmul = clip / self.scale
        self.step_count += 1
        b1, b2 = self.betas
        bc1 = 1 - b1 ** self.step_count
        bc2 = 1 - b2 ** self.step_count
        chunk = 1 << 24
        for (a, b), decay in zip(self.offsets, self.decay):
            for s in range(a, b, chunk):
                e = min(b, s + chunk)
                g = self.staging[s:e].float().mul_(gmul)
                m, v, w = self.exp_avg[s:e], self.exp_avg_sq[s:e], self.master[s:e]
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                if decay and self.wd:
                    w.mul_(1 - lr * self.wd)
                denom = (v / bc2).sqrt_().add_(self.eps)
                w.addcdiv_(m, denom, value=-lr / bc1)
                self.staging[s:e].copy_(w)
        for p, (a, b) in zip(self.params, self.offsets):
            p.data.copy_(self.staging[a:b].view_as(p), non_blocking=True)
        self._sync()
        if self.half:
            self.good_steps += 1
            if self.good_steps % 1000 == 0 and self.scale < 2.0 ** 20:
                self.scale *= 2
        return {"skipped": 0, "grad_norm": norm, "scale": self.scale}

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    # -- persistence -----------------------------------------------------------------
    def release_optimizer(self):
        """Free the AdamW state (8 GB of RAM) before exporting. Training cannot continue after this."""
        self.exp_avg = self.exp_avg_sq = self.staging = None
        import gc

        gc.collect()

    def master_model(self) -> PretrainLM:
        """A CPU fp32 copy of the model with the exact master weights."""
        m = PretrainLM(self.model.config)
        seen, params = set(), []
        for _, p in m.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        with torch.no_grad():
            for p, (a, b) in zip(params, self.offsets):
                p.copy_(self.master[a:b].view_as(p))
        return m.eval()

    def state_dict(self) -> dict:
        return {"master": self.master, "exp_avg": self.exp_avg, "exp_avg_sq": self.exp_avg_sq,
                "step_count": self.step_count, "scale": self.scale, "good_steps": self.good_steps,
                "skipped": self.skipped, "names": self.names}

    def load_state_dict(self, sd: dict):
        if sd["names"] != self.names or sd["master"].numel() != self.numel:
            raise RuntimeError("Checkpoint does not match this model shape")
        self.master.copy_(sd["master"])
        self.exp_avg.copy_(sd["exp_avg"])
        self.exp_avg_sq.copy_(sd["exp_avg_sq"])
        self.step_count, self.scale = sd["step_count"], sd["scale"]
        self.good_steps, self.skipped = sd["good_steps"], sd["skipped"]
        with torch.no_grad():
            for p, (a, b) in zip(self.params, self.offsets):
                p.data.copy_(self.master[a:b].view_as(p).to(p.dtype))


def save_checkpoint(run_dir: Path, engine: OffloadEngine, extra: dict, keep: int = 2) -> Path:
    ckdir = Path(run_dir) / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)
    step = extra["step"]
    final = ckdir / f"step_{step:08d}.pt"
    tmp = final.with_suffix(".tmp")
    torch.save({"engine": engine.state_dict(), "extra": extra}, tmp)
    os.replace(tmp, final)
    for old in sorted(ckdir.glob("step_*.pt"))[:-keep]:
        old.unlink(missing_ok=True)
    return final


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    cks = sorted((Path(run_dir) / "checkpoints").glob("step_*.pt"))
    return cks[-1] if cks else None


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def export_hf(model: PretrainLM, tok, out: Path, instruct: bool, meta: dict):
    """Write a standard Hugging Face Llama folder (fp16 safetensors + tokenizer + generation config)."""
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    hf = model.to_hf().to(torch.float16)
    hf.config.bos_token_id = tok.bos_token_id
    hf.config.pad_token_id = tok.pad_token_id
    eos = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("<eos>")] if instruct \
        else tok.convert_tokens_to_ids("<eos>")
    hf.config.eos_token_id = eos
    hf.generation_config.bos_token_id = tok.bos_token_id
    hf.generation_config.eos_token_id = eos
    hf.generation_config.pad_token_id = tok.pad_token_id
    hf.save_pretrained(str(tmp))
    save_tokenizer(tok, tmp, instruct=instruct)
    (tmp / "klyce_info.json").write_text(json.dumps(meta, indent=2, default=str))
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return out


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
class BlockSampler:
    """Random, resumable order over fixed-length blocks of a flat uint16 token file."""

    def __init__(self, tokens: np.ndarray, seq_len: int, seed: int = 1234):
        self.tokens, self.seq_len = tokens, seq_len
        self.n_blocks = (len(tokens) - 1) // seq_len
        if self.n_blocks < 1:
            raise ValueError(f"Need more than {seq_len} tokens, have {len(tokens)}")
        self.seed = seed

    def order(self, epoch: int) -> np.ndarray:
        return np.random.default_rng(self.seed + epoch).permutation(self.n_blocks)

    def batch(self, idx: np.ndarray) -> torch.Tensor:
        L = self.seq_len
        arr = np.stack([np.asarray(self.tokens[i * L:(i + 1) * L], dtype=np.int64) for i in idx])
        return torch.from_numpy(arr)


def open_tokens(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def restore_args(args, saved: dict, keep=("export_only", "fresh", "hours", "device")):
    """On resume, reuse the settings of the original run unless a flag is given again on the command line,
    so `python train.py --micro-batch 1` followed by plain `python train.py` still continues the same run."""
    import sys

    given = {a.split("=")[0].lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
    for k, v in (saved or {}).items():
        if k in keep or k in given or not hasattr(args, k):
            continue
        setattr(args, k, v)
    return args


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0
