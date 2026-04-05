# nano-gpt2

`nano-gpt2` is a compact educational implementation of an older GPT-2 style decoder-only transformer in PyTorch.

The goal is not scale, speed, or production training. The goal is to make the core ideas behind GPT-2 legible:

- autoregressive next-token prediction
- learned token and positional embeddings
- masked multi-head self-attention
- feed-forward MLP blocks
- residual connections and layer normalization
- weight tying between the token embedding table and output head

## What This Project Includes

- A small GPT-2-like model implementation in [nanogpt2/model.py](/home/oem/nano-gpt2/nanogpt2/model.py)
- Simple config objects in [nanogpt2/config.py](/home/oem/nano-gpt2/nanogpt2/config.py)
- A tiny character tokenizer in [nanogpt2/tokenizer.py](/home/oem/nano-gpt2/nanogpt2/tokenizer.py)
- A basic language modeling dataset helper in [nanogpt2/data.py](/home/oem/nano-gpt2/nanogpt2/data.py)
- A minimal training loop in [nanogpt2/train.py](/home/oem/nano-gpt2/nanogpt2/train.py)
- Checkpoint save/load helpers in [nanogpt2/checkpoint.py](/home/oem/nano-gpt2/nanogpt2/checkpoint.py)
- A tiny training script in [scripts/train_tiny.py](/home/oem/nano-gpt2/scripts/train_tiny.py)
- A text generation script in [scripts/generate.py](/home/oem/nano-gpt2/scripts/generate.py)
- Tests in [tests](/home/oem/nano-gpt2/tests)
- Detailed docs in [docs/theory.md](/home/oem/nano-gpt2/docs/theory.md) and [docs/implementation.md](/home/oem/nano-gpt2/docs/implementation.md)

## Quick Start

```bash
cd /home/oem/nano-gpt2
python3 -m unittest discover -s tests
python3 scripts/train_tiny.py
```

After training, generate text with:

```bash
python3 scripts/generate.py \
  --checkpoint examples/artifacts/tiny_gpt2.pt \
  --tokenizer examples/artifacts/tokenizer.json \
  --prompt "To build"
```

## Design Philosophy

This project intentionally prefers clarity over fidelity in several places:

- It uses a character tokenizer instead of byte-level BPE.
- It uses a tiny single-file training loop rather than a distributed training stack.
- It exposes the masking and residual structure directly.
- It does not include mixed precision, flash attention, fused kernels, data parallelism, or large-scale checkpoint management.

That means the model is structurally close to GPT-2, but operationally much smaller and simpler.

## How Close It Is to GPT-2

Close in core architecture:

- decoder-only transformer
- causal attention mask
- learned positional embeddings
- pre-layer-normalized residual blocks
- GELU feed-forward network
- tied token embedding/output weights
- next-token cross-entropy objective

Not close in training stack or tokenizer:

- no byte-level BPE
- much smaller dimensions
- no large web corpus
- no large-scale optimization tricks
- no exact OpenAI checkpoint or hyperparameter reproduction

This makes `nano-gpt2` a faithful teaching model for GPT-2 ideas, but not a reproduction of GPT-2 capability.

