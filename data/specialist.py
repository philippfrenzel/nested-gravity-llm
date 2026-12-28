"""Question-answer pairs for the specialist task and their character encoding.

A pair becomes `question <separator> answer <end>`. Both marks are token ids
beyond the character inventory, so nobody can type them. The inventory is built
from the source corpus and the training pairs only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

from .tokenizer import CharacterTokenizer


UNKNOWN_ANSWER = "Das weiß ich nicht."
FIELDS = ("question", "answer", "fact", "source")
SECOND_STORY_HEADING = "Cinderella - Zweite Erzählung"


def normalize_question(question: str) -> str:
    """Case, punctuation and spacing removed, to detect the same question twice."""
    return " ".join(re.sub(r"[^\w\s]", " ", question.casefold()).split())


def _read_pairs(path: Path, story: str) -> List[Dict[str, str]]:
    """All rows of one JSONL file; raises ValueError naming the file and line."""
    pairs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: not valid JSON") from error
        if not isinstance(row, dict) or set(row) != set(FIELDS) or not all(isinstance(row[key], str) for key in FIELDS):
            raise ValueError(f"{path}:{number}: expected the text fields {FIELDS}")
        if not row["question"].strip() or not row["answer"].strip() or not row["fact"]:
            raise ValueError(f"{path}:{number}: question, answer and fact must not be empty")
        if row["fact"].startswith("unknown"):
            if row["source"] or row["answer"] != UNKNOWN_ANSWER:
                raise ValueError(f"{path}:{number}: unanswerable rows have no source and answer {UNKNOWN_ANSWER!r}")
        elif not row["source"] or row["source"] not in story:
            raise ValueError(f"{path}:{number}: source is not a quote from the first story")
        pairs.append(row)
    if not pairs:
        raise ValueError(f"{path}: no question-answer pairs")
    return pairs


@dataclass
class SpecialistDataset:
    """Loaded splits plus the tokenizer shared by training, chat and evaluation."""

    tokenizer: CharacterTokenizer
    splits: Dict[str, List[Dict[str, str]]]
    seed: int = 42

    @classmethod
    def load(
        cls, data_dir: str | Path, corpus_path: str | Path, splits: Iterable[str], seed: int = 42
    ) -> "SpecialistDataset":
        """Read only the named splits (train is always read for the inventory).

        Raises FileNotFoundError for a missing file and ValueError for bad content;
        there is no fallback text.
        """
        corpus = Path(corpus_path).read_text(encoding="utf-8")
        story = corpus.split(SECOND_STORY_HEADING)[0]
        train = _read_pairs(Path(data_dir) / "train.jsonl", story)
        inventory = corpus + "".join(row["question"] + row["answer"] for row in train)
        tokenizer = CharacterTokenizer.from_text(inventory)
        loaded = {}
        for split in splits:
            path = Path(data_dir) / f"{split}.jsonl"
            loaded[split] = train if split == "train" else _read_pairs(path, story)
            unknown = {char for row in loaded[split] for char in row["question"] + row["answer"]} - set(tokenizer.vocab)
            if unknown:
                raise ValueError(f"{path}: characters outside the inventory: {''.join(sorted(unknown))!r}")
        return cls(tokenizer=tokenizer, splits=loaded, seed=seed)

    @property
    def separator_id(self) -> int:
        return len(self.tokenizer.vocab)

    @property
    def end_id(self) -> int:
        return len(self.tokenizer.vocab) + 1

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer.vocab) + 2

    def encode_question(self, question: str) -> List[int]:
        """The tokens the model sees before it has to answer."""
        return self.tokenizer.encode(question) + [self.separator_id]

    def _batch(self, pairs: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        """Right-padded rows; the mask selects the answer characters and the end mark."""
        encoded = []
        for pair in pairs:
            prompt = self.encode_question(pair["question"])
            encoded.append((len(prompt), prompt + self.tokenizer.encode(pair["answer"]) + [self.end_id]))
        width = max(len(tokens) for _, tokens in encoded) - 1
        inputs = torch.full((len(encoded), width), self.end_id, dtype=torch.long)
        targets = inputs.clone()
        target_mask = torch.zeros_like(inputs, dtype=torch.bool)
        for row, (prompt_length, tokens) in enumerate(encoded):
            length = len(tokens) - 1
            inputs[row, :length] = torch.tensor(tokens[:-1])
            targets[row, :length] = torch.tensor(tokens[1:])
            target_mask[row, prompt_length - 1 : length] = True
        return {"inputs": inputs, "targets": targets, "target_mask": target_mask, "targets_are_aligned": True}

    def full_batch(self, split: str) -> Dict[str, torch.Tensor]:
        return self._batch(self.splits[split])

    def sample_batch(self, split: str, batch_size: int, step: int = 0) -> Dict[str, torch.Tensor]:
        """Training walks through seeded shuffles of all pairs; other splits return every pair."""
        if split != "train":
            return self.full_batch(split)
        pairs = self.splits[split]
        first = step * batch_size
        chosen = []
        for position in range(first, first + batch_size):
            shuffle, offset = divmod(position, len(pairs))
            chosen.append(pairs[np.random.default_rng(self.seed + shuffle).permutation(len(pairs))[offset]])
        return self._batch(chosen)
