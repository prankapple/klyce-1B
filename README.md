<div align="center">
  <img src="docs/k-logo.png" width="200px">
</div>

# Klyce 1B

Klyce is a 1.04-billion-parameter language model that you train from scratch on your own PC. It is built with the [`pretrain`](https://pypi.org/project/pretrain/) library and sized for this machine:

| Component| Specs |
|---|---|
| GPU | MSI GTX 1070 Ti, 8 GB (Pascal: no bf16, no tensor cores, no FlashAttention) |
| RAM | 24 GB |
| Disk | 1 TB |

At the end you get four things:

| folder / file | what it is |
|---|---|
| `klyce-1B/` | the pretrained base model, Hugging Face format |
| `klyce-1B-instruct/` | the chat model (instruction-tuned), Hugging Face format |
| `gguf/klyce-1B-*.gguf` | the base model as GGUF: F16, Q8_0 and Q4_K_M |
| `gguf/klyce-1B-instruct-*.gguf` | the chat model as GGUF, for llama.cpp, LM Studio, Ollama and similar apps |

> **Read this first: how long it takes.** A 1B model has to process a lot of text, and a GTX 1070 Ti is a 2017 card. Expect roughly **300 to 450 tokens per second**, which is **25 to 40 million tokens a day**. The default plan of 2 billion tokens takes about **2 to 3 months of training time**. You don't have to run it non-stop: train in sessions (for example `python train.py --hours 8` every night), and each session continues where the last one stopped. The full "compute-optimal" amount for 1B parameters, about 21 billion tokens, would take **1.5 to 2.5 years**, so this kit doesn't aim for it. Run `python check_setup.py --train-test` to measure your real speed before you commit. The full table is in [Time, quality and what to expect](#time-quality-and-what-to-expect).

---

## Model

| | Klyce-1B |
|---|---|
| parameters | 1,038,682,112 |
| architecture | Llama-style decoder: RMSNorm, RoPE, SwiGLU, grouped-query attention (`pretrain.models.PretrainLM`) |
| layers / width | 16 layers, d_model 2048, MLP 8192 |
| heads | 32 query heads, 8 key/value heads (head dim 64) |
| context | 2,048 tokens |
| vocabulary | 32,000 byte-level BPE tokens, trained on your data, with ChatML tokens `<\|im_start\|>` `<\|im_end\|>` |
| embeddings | tied input/output |
| export | standard `LlamaForCausalLM`, so it works with `transformers`, llama.cpp, vLLM and others |

### How a 1B model trains on an 8 GB card with no bf16

A normal fp32 + AdamW setup needs about 16 GB of VRAM for 1B parameters before activations, so it can't fit. Klyce splits the work between the GPU and system RAM, in the same way as ZeRO-Offload:

* **On the GPU (about 5 to 6 GB):** fp16 weights (2.1 GB), fp16 gradients (2.1 GB), and activations. Gradient checkpointing and a chunked loss keep the activations small.
* **In RAM (about 15 GB):** fp32 master weights plus AdamW's two moment buffers (3 × 4.2 GB), and a 2.1 GB fp16 transfer buffer.
* For each optimizer step, the gradients go to RAM, AdamW runs on the CPU, and the new fp16 weights go back to the GPU. With 32 accumulated micro-batches per step, that takes a few seconds out of every several minutes.
* Dynamic loss scaling protects the fp16 gradients. A few `SKIPPED (fp16 overflow)` lines at the start are normal.
* The GPU computes in fp16 storage with fp32 accumulation, which is the fast path on Pascal. Attention uses PyTorch's memory-efficient SDPA kernel, which works on Pascal.

This is a full training run, not LoRA: all 1.04B weights are learned, in both pretraining and fine-tuning.

---

## 1. Install (once)

Use Python 3.10, 3.11 or 3.12 and an up-to-date NVIDIA driver (560 or newer). The commands below work on Windows (PowerShell or cmd) and Linux.

```bash
cd klyce
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

# 1) PyTorch FIRST. 2.14 + CUDA 12.6 is the last official build with GTX 10xx (Pascal) support.
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126

# 2) everything else (the pretrain library, transformers, datasets ...)
pip install -r requirements.txt
```

> Don't let pip upgrade torch to 2.15 or newer. Those builds no longer include Pascal kernels, and you would get `no kernel image is available`. `check_setup.py` warns you if this happens.

You also need [git](https://git-scm.com) for the GGUF step, which downloads llama.cpp's converter.

## 2. Check the PC and measure the speed

```bash
python check_setup.py               # versions, GPU, RAM, disk, matmul speed
python check_setup.py --train-test  # builds the real 1B model, runs 3 training steps, prints YOUR time estimates
```

If `--train-test` runs out of GPU memory, close programs that use the GPU (browsers, games) and use `--micro-batch 1` here and in `train.py`. If it runs out of RAM, close programs until about 16 GB is free.

## 3. Prepare the data (a few hours, about 4 GB of disk)

```bash
python prepare_data.py
```

By default, this streams about **2 billion tokens** of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, high-quality English educational web text). It then:

1. trains the 32k Klyce tokenizer on 200,000 documents (with `pretrain.train_bpe_tokenizer`) and saves it to `data/tokenizer/`
2. tokenizes the text into `data/train.bin` and `data/val.bin`

You can press Ctrl+C at any time. Run the same command again to continue where it stopped.

Options:

```bash
python prepare_data.py --tokens 1B                       # less data, if you plan a shorter run
python prepare_data.py --tokens 5B                       # more
python prepare_data.py --local my_books/ --local notes.txt   # add your own .txt/.md/.jsonl/.csv files
python prepare_data.py --dataset "HuggingFaceFW/fineweb-edu:sample-10BT#text" \
                       --dataset "wikimedia/wikipedia:20231101.en#text"   # mix Hub datasets
```

Dataset specs use the pretrain library's format: `repo[:config][@split][#text_field]`. If the Hub rate-limits you, run `hf auth login` once with a free Hugging Face account.

## 4. Pretrain Klyce-1B (weeks to months)

```bash
python train.py                 # one pass over data/train.bin (2B tokens by default)
python train.py --tokens 500M   # a shorter run, with the LR decay placed at 500M
```

Each line of output shows the loss, the learning rate, tokens/s, VRAM use and the ETA. Every 200 steps you also get a validation loss and a sample sentence, so you can watch the model learn. Logs are written to `runs/klyce-1B/log.jsonl`.

### You don't have to run it for months non-stop

Training happens in **sessions**. Each session continues exactly where the last one stopped: same weights, optimizer state, learning-rate schedule and position in the data. The ETA counts training time only, so 2 to 3 months means 2 to 3 months *of training*, spread over as many sessions as you like.

```bash
python train.py --hours 8       # train for 8 hours (overnight), then save and stop by itself
python train.py --hours 8       # next night: same command, continues from where it stopped
python train.py                 # or run with no time limit and press Ctrl+C when you need the PC
```

* **`--hours N`:** trains for N hours, saves a checkpoint and exits cleanly. Good for overnight or while you're at work.
* **Ctrl+C (press once):** finishes the current step (a few minutes), saves a checkpoint and exits. Press twice to quit immediately and lose the progress since the last checkpoint.
* **Automatic checkpoints every 30 minutes:** if the PC crashes, loses power or restarts for Windows Update, you lose at most about 30 minutes. Change this with `--save-every-min`.
* **Plain `python train.py` resumes the original run.** Settings such as `--tokens` and `--micro-batch` are remembered from the first session. Only flags you type again are changed.
* Checkpoints are about 12.5 GB each, and the last 2 are kept in `runs/klyce-1B/checkpoints/`. Starting over needs `--fresh`.
* **When the budget is reached:** `klyce-1B/` is written automatically, in Hugging Face format (fp16 safetensors, about 2.1 GB).
* **Want a model before the run ends?** `python train.py --export-only` writes `klyce-1B/` from the latest checkpoint at any point between sessions. Afterwards you can keep training as normal.
* **Learning rate:** warmup, then constant, then a linear decay over the last 20% of the budget. Until the decay starts, you can raise `--tokens` and keep going without wasting anything.

Useful flags: `--micro-batch 1` (less VRAM), `--no-grad-ckpt` (about 25% faster if it fits; try it with `--micro-batch 1`), `--grad-accum`, `--lr`, `--save-every-min`.

## 5. Fine-tune into Klyce-1B-Instruct (1 to 3 days)

```bash
python finetune.py
```

This trains on 100,000 conversations from [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), a chat dataset made for small models, and writes **`klyce-1B-instruct/`**. It is a full fine-tune of all weights, using the same RAM-offload engine. Only the assistant replies are trained. Sessions work the same way as in `train.py`: `--hours N`, Ctrl+C, and checkpoints every 30 minutes, and running `python finetune.py` again continues.

```bash
python finetune.py --max-examples 30000            # faster
python finetune.py --dataset my_chats.jsonl        # your own data
python finetune.py --dataset "hf:yahma/alpaca-cleaned" --dataset my_chats.jsonl
```

Supported record formats: `{"messages":[{"role":"user","content":...},{"role":"assistant","content":...}]}`, ShareGPT `{"conversations":[{"from":"human","value":...},{"from":"gpt","value":...}]}`, `{"instruction","input","output"}` and `{"prompt","response"}`.

The chat format is ChatML, and the default system prompt is *"You are Klyce, a helpful AI assistant."*

## 6. Chat

```bash
python chat.py                          # Klyce-1B-Instruct, streaming chat
python chat.py --model klyce-1B         # base model: it continues whatever text you type
python chat.py --temperature 0.3 --system "You are Klyce. Answer briefly."
```

In chat, `/reset` clears the history, `/system <text>` changes the system prompt and `/exit` quits. The model uses about 2.5 GB of VRAM in fp16, and it also runs (slowly) on the CPU with `--device cpu`.

## 7. Convert to GGUF

```bash
python convert_to_gguf.py
```

The first run clones llama.cpp into `./llama.cpp` and uses its official `convert_hf_to_gguf.py`, so the files include the tokenizer and chat template. For each model it writes:

| file | size | use |
|---|---|---|
| `gguf/<model>-F16.gguf` | ~2.1 GB | full quality |
| `gguf/<model>-Q8_0.gguf` | ~1.1 GB | near-lossless, recommended |
| `gguf/<model>-Q4_K_M.gguf` | ~0.65 GB | smallest; needs `llama-quantize` |

`Q4_K_M` needs the `llama-quantize` program. Download a llama.cpp release from <https://github.com/ggml-org/llama.cpp/releases> (on Windows, the `bin-win-cuda` or `bin-win-cpu` zip) and run:

```bash
python convert_to_gguf.py --quantize-bin "C:\llama.cpp\llama-quantize.exe"
```

Otherwise it is skipped, and you still get F16 and Q8_0.

To run a GGUF:

```bash
llama-cli -m gguf/klyce-1B-instruct-Q8_0.gguf -cnv          # llama.cpp release
python chat.py --model gguf/klyce-1B-instruct-Q8_0.gguf     # needs: pip install llama-cpp-python
```

You can also load the file in LM Studio or Ollama. For Ollama, use a Modelfile containing `FROM ./klyce-1B-instruct-Q8_0.gguf`.

---

## Time, quality and what to expect

These are estimates for a GTX 1070 Ti (8.2 TFLOPS fp32 peak) training at about 35 to 50% utilization, about 9.4 GFLOP per token with gradient checkpointing. **Your real numbers come from `check_setup.py --train-test`.**

| tokens seen | time on a 1070 Ti | what you get, roughly |
|---|---|---|
| 100M | 3 to 4 days | grammatical-looking text that wanders off topic |
| 500M | 2 to 3 weeks | readable paragraphs and some general knowledge |
| 1B | 1 to 1.5 months | coherent text on common topics |
| **2B (default)** | **2 to 3 months** | noticeably better; still a small, weak model |
| 5B | 4 to 6 months | |
| 21B (compute-optimal for 1B) | 1.5 to 2.5 years | not realistic on one 1070 Ti |
| fine-tune (100k conversations, about 60M tokens) | 1.5 to 3 days | follows the chat format and answers simple questions |

An honest comparison: open 1B models like TinyLlama and SmolLM were trained on 1 to 11 trillion tokens using clusters of modern GPUs. A Klyce-1B trained on 1 to 2B tokens is a real, working model that you made yourself, but it will be far less knowledgeable than those models. It will often be wrong and will be weak at reasoning and maths. Treat it as a learning project and a base to improve on.

If you want a stronger model sooner, you can:

* **Train a smaller model to the same quality faster:** the same scripts run any shape. The test shapes in `klyce_core.py` show the format.
* **Train for longer:** the scripts are built to run for months. They pause and resume safely, and checkpoints survive crashes and reboots.
* **Use better data:** mixing in your own focused data helps more than random web text.

### Resource use

| | pretraining | fine-tuning | chat (fp16) | chat (GGUF Q8_0) |
|---|---|---|---|---|
| VRAM | ~5 to 6 GB | ~5 to 6 GB | ~2.5 GB | ~1.5 GB |
| RAM | ~16 GB | ~16 GB | ~3 GB | ~1.5 GB |
| disk | data 4 GB + checkpoints 25 GB | 25 GB | | |

The whole project uses about 60 GB of your 1 TB.

---

## Files

| file | what it does |
|---|---|
| `check_setup.py` | checks versions, the GPU, RAM and disk, and measures your training speed |
| `prepare_data.py` | streams the data, trains the tokenizer and writes `data/train.bin` |
| `train.py` | pretrains from scratch, then writes `klyce-1B/` |
| `finetune.py` | instruction-tunes, then writes `klyce-1B-instruct/` |
| `chat.py` | chats with a Hugging Face folder or a GGUF file |
| `convert_to_gguf.py` | converts both models to GGUF with llama.cpp |
| `klyce_core.py` | shared code: model shape, tokenizer and chat format, the RAM-offload engine, checkpoints, export |
| `requirements.txt` | Python packages, installed after PyTorch |

## Troubleshooting

* **`CUDA error: no kernel image is available`:** your torch is too new for Pascal. Reinstall with `pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126 --force-reinstall`.
* **`CUDA out of memory`:** use `--micro-batch 1` and keep gradient checkpointing on. Close anything else that uses the GPU, because a monitor on the same card takes 300 to 500 MB.
* **RAM full / Windows becomes very slow:** training needs about 16 GB free. Close browsers, and make sure the Windows page file is enabled.
* **The loss goes to `nan` and stays there:** stop with Ctrl+C, then restart with a lower `--lr`, for example `2e-4`. Training resumes from the last checkpoint.
* **Many `SKIPPED (fp16 overflow)` lines:** a few at the start are expected. If they never stop, lower `--lr`.
* **The Hub stops streaming:** run `hf auth login`, then rerun `prepare_data.py`, which resumes where it stopped.
* **`convert_to_gguf.py` fails inside llama.cpp:** a newer llama.cpp may have changed. Delete `./llama.cpp` and pin a release with `--llama-cpp-ref <tag>`.

## License

The scripts are Apache-2.0. Check the licenses of the datasets you use: FineWeb-Edu is ODC-By and smol-smoltalk is Apache-2.0.
