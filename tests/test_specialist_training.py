"""Tests for training the specialist task through train.py."""

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from config import build_config, set_seed
from tests.specialist_support import CORPUS, DATA_DIR, ROOT, train_tiny
from train import load_dataset, make_model

PROFILE = ROOT / "configs" / "specialist.yaml"


class SpecialistProfileTests(unittest.TestCase):
    def test_profile_stays_within_the_budget(self):
        config = build_config(SimpleNamespace(config=str(PROFILE)))
        config.text_path = str(CORPUS)
        config.specialist_data_dir = str(DATA_DIR)
        config.vocab_size = load_dataset(config, ("train",)).vocab_size

        parameters = sum(parameter.numel() for parameter in make_model(config).parameters())

        self.assertEqual(config.task, "specialist")
        self.assertEqual(config.seed, 42)
        self.assertLessEqual(parameters, 1_000_000)
        self.assertLessEqual(config.epochs * config.steps_per_epoch, 1200)
        self.assertLessEqual(config.batch_size, 16)


class SpecialistRunTests(unittest.TestCase):
    def run_tiny(self, data_dir=DATA_DIR, **overrides):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        checkpoint = train_tiny(root, data_dir, **overrides)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        summary = json.loads((root / "metrics" / "nested_gravity_specialist_qa.json").read_text(encoding="utf-8"))
        return payload, summary

    def test_short_run_updates_weights_and_keeps_the_best_epoch(self):
        payload, summary = self.run_tiny(epochs=4, learning_rate=0.05, early_stopping_patience=4)

        losses = [row["validation_loss"] for row in summary["history"]]
        self.assertTrue(all(math.isfinite(row["train_loss"]) for row in summary["history"]))
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertEqual(summary["best_epoch"], losses.index(min(losses)) + 1)
        self.assertEqual(payload["history"][-1]["epoch"], summary["best_epoch"])
        self.assertEqual(summary["steps"], 8)
        set_seed(42)
        config = build_config(SimpleNamespace())
        for key, value in payload["config"].items():
            setattr(config, key, value)
        untrained = make_model(config)
        self.assertEqual(summary["parameter_count"], sum(p.numel() for p in untrained.parameters()))
        self.assertFalse(torch.equal(payload["model_state"]["embedding.weight"], untrained.embedding.weight))

    def test_checkpoint_records_the_character_inventory(self):
        payload, _ = self.run_tiny()

        self.assertIn("?", payload["vocab"])
        self.assertEqual(payload["config"]["vocab_size"], len(payload["vocab"]) + 2)

    def test_training_never_opens_the_test_file(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        data_dir = Path(temporary.name) / "data"
        shutil.copytree(DATA_DIR, data_dir)
        (data_dir / "test.jsonl").unlink()

        self.run_tiny(data_dir)

    def test_validation_always_uses_all_pairs(self):
        config = build_config(SimpleNamespace(config=str(PROFILE)))
        config.text_path = str(CORPUS)
        config.specialist_data_dir = str(DATA_DIR)
        dataset = load_dataset(config, ("train", "val"))
        from train import get_batch

        for step in (0, 3):
            self.assertEqual(get_batch(config, "val", step, dataset)["inputs"].shape[0], 14)
        self.assertEqual(get_batch(config, "train", 0, dataset, epoch=1)["inputs"].shape[0], 16)


if __name__ == "__main__":
    unittest.main()
