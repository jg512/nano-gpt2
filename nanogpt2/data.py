from __future__ import annotations

import torch


class LanguageModelingDataset:
    def __init__(self, token_ids: torch.Tensor, block_size: int) -> None:
        if token_ids.ndim != 1:
            raise ValueError("token_ids must be a 1D tensor.")
        if token_ids.numel() <= block_size:
            raise ValueError("token_ids must be longer than block_size.")
        self.token_ids = token_ids
        self.block_size = block_size

    def __len__(self) -> int:
        return self.token_ids.numel() - self.block_size

    def get_batch(self, batch_size: int, device: str | torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(self), (batch_size,))
        x = torch.stack([self.token_ids[i : i + self.block_size] for i in starts])
        y = torch.stack([self.token_ids[i + 1 : i + self.block_size + 1] for i in starts])
        if device is not None:
            x = x.to(device)
            y = y.to(device)
        return x, y

