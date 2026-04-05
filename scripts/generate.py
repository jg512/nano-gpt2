from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from nanogpt2.checkpoint import load_checkpoint


def build_tokenizer_from_json(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    with path.open("r", encoding="utf-8") as f:
        stoi = json.load(f)
    itos = {idx: ch for ch, idx in stoi.items()}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text]


def decode(ids: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[idx] for idx in ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    stoi, itos = build_tokenizer_from_json(Path(args.tokenizer))
    model = load_checkpoint(args.checkpoint, map_location="cpu")
    prompt = torch.tensor([encode(args.prompt, stoi)], dtype=torch.long)
    output = model.generate(prompt, max_new_tokens=args.max_new_tokens)
    print(decode(output[0].tolist(), itos))


if __name__ == "__main__":
    main()
