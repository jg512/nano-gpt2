from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import GPT2Config
from .model import NanoGPT2


def save_checkpoint(model: NanoGPT2, path: str | Path) -> None:
    path = Path(path)
    payload = {
        "config": model.config.__dict__,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> NanoGPT2:
    payload = torch.load(Path(path), map_location=map_location)
    config = GPT2Config(**payload["config"])
    model = NanoGPT2(config)
    model.load_state_dict(payload["state_dict"])
    return model


def save_tokenizer_metadata(stoi: dict[str, int], path: str | Path) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(stoi, f, ensure_ascii=True, indent=2)

