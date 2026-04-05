from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from nanogpt2 import CharTokenizer, GPT2Config, NanoGPT2
from nanogpt2.checkpoint import save_checkpoint, save_tokenizer_metadata
from nanogpt2.data import LanguageModelingDataset
from nanogpt2.train import TrainingConfig, train_model


def main() -> None:
    sample_text = (
        "To build a language model from scratch, we begin with tokens, embeddings, "
        "self-attention, residual streams, and a next-token prediction objective.\n"
    ) * 50

    tokenizer = CharTokenizer.from_text(sample_text)
    token_ids = tokenizer.encode_tensor(sample_text)
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.1,
    )
    model = NanoGPT2(config)
    dataset = LanguageModelingDataset(token_ids, block_size=config.block_size)
    losses = train_model(
        model,
        dataset,
        TrainingConfig(batch_size=16, max_steps=100, eval_interval=20, device="cpu"),
    )

    artifacts_dir = Path(PROJECT_ROOT) / "examples" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, artifacts_dir / "tiny_gpt2.pt")
    save_tokenizer_metadata(tokenizer.stoi, artifacts_dir / "tokenizer.json")
    prompt = tokenizer.encode_tensor("To build", device="cpu").unsqueeze(0)
    generated = model.generate(prompt, max_new_tokens=80, temperature=0.9, top_k=10)
    print("\nGenerated sample:\n")
    print(tokenizer.decode(generated[0].tolist()))
    print(f"\nFinal loss: {losses[-1]:.4f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()

