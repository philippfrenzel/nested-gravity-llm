from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .tokenizer import CharacterTokenizer


DEFAULT_TEXT = "\n".join(
    [
        "Der Mond steht über dem stillen See.",
        "Die Stadt erwacht, während der Wind durch die Straßen zieht.",
        "Zwischen alten Häusern klingt leise ein entferntes Lied.",
        "Am Morgen glitzern Tropfen auf dem Gras wie kleine Sterne.",
    ]
    * 128
)


@dataclass
class CharacterTextDataset:
    """Character windows over one corpus, split 80/10/10 into train, val and test.

    anchor_fraction is the share of each training batch that starts at a
    paragraph start, the way a chat prompt has no preceding text. It must lie
    in [0, 1]; without any paragraph start all windows stay uniformly drawn.
    """

    text: str
    sequence_length: int = 128
    seed: int = 42
    anchor_fraction: float = 0.0

    def __post_init__(self) -> None:
        """Reject an anchor share that is no fraction of a batch, NaN included."""
        if not 0.0 <= self.anchor_fraction <= 1.0:
            raise ValueError(f"anchor_fraction must be between 0 and 1, got {self.anchor_fraction}")

    @classmethod
    def from_path(
        cls, path: str | None, sequence_length: int = 128, seed: int = 42, anchor_fraction: float = 0.0
    ) -> "CharacterTextDataset":
        source = Path(path) if path else Path("data/text.txt")
        if source.exists():
            text = source.read_text(encoding="utf-8")
        else:
            text = DEFAULT_TEXT
        return cls(text=text, sequence_length=sequence_length, seed=seed, anchor_fraction=anchor_fraction)

    @property
    def tokenizer(self) -> CharacterTokenizer:
        return CharacterTokenizer.from_text(self.text)

    def split(self) -> Dict[str, torch.Tensor]:
        encoded = np.array(self.tokenizer.encode(self.text), dtype=np.int64)
        n = len(encoded)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        return {
            "train": torch.tensor(encoded[:train_end], dtype=torch.long),
            "val": torch.tensor(encoded[train_end:val_end], dtype=torch.long),
            "test": torch.tensor(encoded[val_end:], dtype=torch.long),
        }

    def paragraph_starts(self, length: int) -> np.ndarray:
        """Positions below `length` that open the text or follow a blank line."""
        # One encoded token per character, so text offsets are token positions.
        starts = [match.end() for match in re.finditer(r"(?:\A|\n\s*\n)(?=\S)", self.text)]
        return np.array([start for start in starts if start < length], dtype=np.int64)

    def sample_batch(self, split: str, batch_size: int, step: int = 0) -> Dict[str, torch.Tensor]:
        data = self.split()[split]
        generator = np.random.default_rng(self.seed + {"train": 0, "val": 1, "test": 2}[split] + step * 9973)
        max_start = len(data) - (self.sequence_length + 1)
        if max_start < 0:
            raise ValueError(
                f"Split '{split}' is too short for sequence_length={self.sequence_length}: "
                f"need at least {self.sequence_length + 1} tokens, got {len(data)}"
            )
        starts = generator.integers(0, max_start + 1, size=batch_size)
        anchored = round(self.anchor_fraction * batch_size) if split == "train" else 0
        candidates = self.paragraph_starts(max_start + 1) if anchored else np.empty(0, dtype=np.int64)
        if candidates.size > 0:
            # Drawn after `starts`, so the remaining rows match an unanchored batch.
            starts[:anchored] = generator.choice(candidates, size=anchored)
        sequences = [data[start : start + self.sequence_length + 1] for start in starts]
        stacked = torch.stack(sequences, dim=0)
        targets = stacked[:, 1:].clone()
        target_mask = torch.ones_like(targets, dtype=torch.bool)
        return {"inputs": stacked[:, :-1], "targets": targets, "target_mask": target_mask, "targets_are_aligned": True}
