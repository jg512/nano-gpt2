from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import LanguageModelingDataset
from .model import NanoGPT2


@dataclass
class TrainingConfig:
    batch_size: int = 16
    max_steps: int = 200
    eval_interval: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    device: str = "cpu"


def train_model(
    model: NanoGPT2,
    dataset: LanguageModelingDataset,
    config: TrainingConfig,
) -> list[float]:
    model.to(config.device)
    model.train()
    optimizer = model.configure_optimizers(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    losses: list[float] = []

    for step in range(config.max_steps):
        x, y = dataset.get_batch(config.batch_size, device=config.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

        if step % config.eval_interval == 0:
            print(f"step={step:04d} loss={loss.item():.4f}")
    return losses

