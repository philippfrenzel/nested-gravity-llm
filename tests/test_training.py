import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from config import ExperimentConfig, build_config, set_seed
from data.text_data import CharacterTextDataset
from data.synthetic import generate_associative_recall_batch, generate_brackets_batch, generate_copy_batch
from models import NestedGravitationalLM
from train import (
    build_ncm_pair_targets,
    build_whitespace_lookup,
    experiment_name,
    extra_task_metrics,
    get_batch,
    main,
    make_model,
    parse_args,
    sequence_metrics,
    train_or_eval_epoch,
)


class TrainingTests(unittest.TestCase):
    def test_training_batches_change_between_epochs(self):
        config = SimpleNamespace(
            task="text",
            batch_size=4,
            seed=42,
            steps_per_epoch=3,
        )
        text_dataset = CharacterTextDataset.from_path(None, sequence_length=16, seed=42)

        first_epoch = get_batch(config, "train", 0, text_dataset, epoch=1)["inputs"]
        second_epoch = get_batch(config, "train", 0, text_dataset, epoch=2)["inputs"]
        validation_one = get_batch(config, "val", 0, text_dataset, epoch=1)["inputs"]
        validation_two = get_batch(config, "val", 0, text_dataset, epoch=2)["inputs"]

        self.assertFalse(torch.equal(first_epoch, second_epoch))
        self.assertTrue(torch.equal(validation_one, validation_two))

    def test_nested_gravity_training_reduces_loss(self):
        set_seed(42)
        model = NestedGravitationalLM(vocab_size=16, embedding_dim=32, hidden_dim=32, gravity_dim=8, num_centers=4, local_window=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        masked_accuracies = []
        for step in range(8):
            batch = generate_copy_batch(batch_size=16, memory_length=4, gap_length=8, vocab_size=16, seed=42 + step)
            logits = model(batch["inputs"])
            metrics = sequence_metrics(logits, batch["targets"], batch["target_mask"])
            loss = metrics["loss"]
            masked_accuracy = extra_task_metrics(
                SimpleNamespace(task="copy", gap_length=8, num_pairs=0),
                logits,
                batch["targets"],
                batch["target_mask"],
                batch["targets_are_aligned"],
            )["accuracy_at_gap_8"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            masked_accuracies.append(masked_accuracy)
        self.assertLess(sum(losses[-4:]) / 4.0, sum(losses[:4]) / 4.0)
        self.assertGreaterEqual(sum(masked_accuracies[-4:]) / 4.0, sum(masked_accuracies[:4]) / 4.0)

    def test_epoch_helper_trains_on_multiple_batches(self):
        set_seed(42)
        model = NestedGravitationalLM(vocab_size=16, embedding_dim=32, hidden_dim=32, gravity_dim=8, num_centers=4, local_window=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        config = SimpleNamespace(
            task="copy",
            batch_size=8,
            memory_length=4,
            gap_length=8,
            vocab_size=16,
            seed=42,
            num_pairs=0,
            max_depth=0,
            noise_tokens=0,
            steps_per_epoch=3,
            val_steps=1,
            center_loss_weight=0.0,
            repulsion_loss_weight=0.0,
            entropy_loss_weight=0.0,
            gradient_clip_norm=1.0,
        )
        metrics = train_or_eval_epoch(config, model, optimizer, "train")
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        self.assertGreater(metrics["gradient_norm"], 0.0)
        self.assertIn("accuracy_at_gap_8", metrics)

        eval_metrics = train_or_eval_epoch(config, model, None, "val")
        self.assertTrue(torch.isfinite(torch.tensor(eval_metrics["loss"])))
        self.assertEqual(eval_metrics["gradient_norm"], 0.0)
        self.assertIn("accuracy_at_gap_8", eval_metrics)

    def test_extra_metrics_cover_other_tasks(self):
        recall_batch = generate_associative_recall_batch(batch_size=2, num_pairs=4, vocab_size=32, seed=42)
        recall_logits = torch.randn(2, recall_batch["inputs"].shape[1], 32)
        recall_metrics = extra_task_metrics(
            SimpleNamespace(task="associative_recall", gap_length=0, num_pairs=4),
            recall_logits,
            recall_batch["targets"],
            recall_batch["target_mask"],
            recall_batch["targets_are_aligned"],
        )
        self.assertIn("accuracy_num_pairs_4", recall_metrics)

        bracket_batch = generate_brackets_batch(batch_size=2, max_depth=4, noise_tokens=1, seed=43)
        bracket_logits = torch.randn(2, bracket_batch["inputs"].shape[1], 16)
        bracket_metrics = extra_task_metrics(
            SimpleNamespace(task="brackets", gap_length=0, num_pairs=0),
            bracket_logits,
            bracket_batch["targets"],
            bracket_batch["target_mask"],
            bracket_batch["targets_are_aligned"],
        )
        self.assertIn("token_accuracy", bracket_metrics)

        text_dataset = CharacterTextDataset.from_path(None, sequence_length=16, seed=42)
        text_batch = text_dataset.sample_batch("train", batch_size=2, step=0)
        text_logits = torch.randn(2, text_batch["inputs"].shape[1], len(text_dataset.tokenizer.vocab))
        text_metrics = sequence_metrics(
            text_logits,
            text_batch["targets"],
            text_batch["target_mask"],
            text_batch["targets_are_aligned"],
        )
        self.assertTrue(torch.isfinite(text_metrics["loss"]))
        text_extra_metrics = extra_task_metrics(
            SimpleNamespace(task="text", gap_length=0, num_pairs=0),
            text_logits,
            text_batch["targets"],
            text_batch["target_mask"],
            text_batch["targets_are_aligned"],
            sequence_loss=float(text_metrics["loss"].item()),
        )
        self.assertIn("bits_per_character", text_extra_metrics)

        bracket_sequence_metrics = sequence_metrics(
            bracket_logits,
            bracket_batch["targets"],
            bracket_batch["target_mask"],
            bracket_batch["targets_are_aligned"],
        )
        self.assertTrue(torch.isfinite(bracket_sequence_metrics["loss"]))

    def test_parse_args_keeps_config_file_values_when_unset(self):
        original_argv = sys.argv[:]
        try:
            sys.argv = ["train.py", "--config", "configs/cinderella.yaml"]
            args = parse_args()
        finally:
            sys.argv = original_argv

        self.assertIsNone(args.model)
        self.assertIsNone(args.task)
        self.assertIsNone(args.epochs)
        self.assertIsNone(args.batch_size)

    def test_training_step_with_bridges_has_finite_gradients_and_updates_weights(self):
        set_seed(42)
        model = NestedGravitationalLM(
            vocab_size=16,
            embedding_dim=32,
            hidden_dim=32,
            gravity_dim=8,
            num_centers=4,
            local_window=4,
            use_nested_bridges=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = generate_copy_batch(batch_size=4, memory_length=4, gap_length=8, vocab_size=16, seed=42)
        before = model.center_value_proj.weight.detach().clone()

        loss = sequence_metrics(model(batch["inputs"]), batch["targets"], batch["target_mask"])["loss"]
        loss.backward()
        optimizer.step()

        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertFalse(torch.equal(model.center_value_proj.weight, before))

    def test_cinderella_profile_stays_within_training_budget(self):
        profile = Path(__file__).resolve().parents[1] / "configs" / "cinderella.yaml"

        config = build_config(SimpleNamespace(config=str(profile)))

        self.assertLessEqual(config.epochs, 20)
        self.assertEqual(config.steps_per_epoch, 60)
        self.assertEqual(config.batch_size, 16)

    def test_anchored_windows_start_at_training_paragraphs(self):
        text = "".join(f"Absatz {index:02d} beginnt hier und endet.\n\n" for index in range(40))
        train_text = text[: int(len(text) * 0.8)]
        paragraph_starts = {m.start() for m in re.finditer("Absatz", train_text) if m.start() <= len(train_text) - 17}
        plain = CharacterTextDataset(text, sequence_length=16, seed=42)
        anchored = CharacterTextDataset(text, sequence_length=16, seed=42, anchor_fraction=0.25)
        tokenizer = plain.tokenizer

        seen = set()
        for step in range(200):
            batch = anchored.sample_batch("train", 16, step=step)
            self.assertTrue(torch.equal(batch["inputs"][4:], plain.sample_batch("train", 16, step=step)["inputs"][4:]))
            self.assertTrue(torch.equal(batch["inputs"][:, 1:], batch["targets"][:, :-1]))
            for row in batch["inputs"][:4].tolist():
                window = tokenizer.decode(row)
                self.assertTrue(window.startswith("Absatz"), window)
                seen.add(train_text.index(window))
        self.assertEqual(seen, paragraph_starts)
        for split in ("val", "test"):
            self.assertTrue(
                torch.equal(anchored.sample_batch(split, 16)["inputs"], plain.sample_batch(split, 16)["inputs"])
            )

    def test_zero_anchor_fraction_keeps_the_previous_batches(self):
        dataset = CharacterTextDataset.from_path(None, sequence_length=16, seed=42)
        data = dataset.split()["train"]
        starts = np.random.default_rng(42 + 3 * 9973).integers(0, len(data) - 17 + 1, size=8)

        inputs = dataset.sample_batch("train", 8, step=3)["inputs"]

        self.assertTrue(torch.equal(inputs, torch.stack([data[start : start + 16] for start in starts])))

    def test_anchor_fraction_outside_zero_to_one_is_rejected(self):
        for fraction in (-0.25, 1.5, float("nan"), float("inf")):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "anchor_fraction"):
                CharacterTextDataset("Absatz " * 40, sequence_length=16, anchor_fraction=fraction)
        for fraction in (0.0, 1.0):
            with self.subTest(fraction=fraction):
                dataset = CharacterTextDataset("Absatz " * 40, sequence_length=16, anchor_fraction=fraction)
                self.assertEqual(tuple(dataset.sample_batch("train", 8)["inputs"].shape), (8, 16))

    def test_anchoring_without_paragraph_starts_keeps_the_uniform_windows(self):
        text = "\n  Absatz ist eingerueckt und endet.\n" * 20
        plain = CharacterTextDataset(text, sequence_length=16, seed=42)
        anchored = CharacterTextDataset(text, sequence_length=16, seed=42, anchor_fraction=0.5)

        self.assertEqual(anchored.paragraph_starts(len(text)).size, 0)
        self.assertTrue(
            torch.equal(anchored.sample_batch("train", 8)["inputs"], plain.sample_batch("train", 8)["inputs"])
        )

    def test_only_the_cinderella_profile_enables_anchoring(self):
        profile = Path(__file__).resolve().parents[1] / "configs" / "cinderella.yaml"

        self.assertEqual(build_config(SimpleNamespace()).text_anchor_fraction, 0.0)
        self.assertEqual(build_config(SimpleNamespace(config=str(profile))).text_anchor_fraction, 0.25)

    def test_only_the_cinderella_profile_normalizes_the_local_force(self):
        profile = Path(__file__).resolve().parents[1] / "configs" / "cinderella.yaml"

        self.assertFalse(build_config(SimpleNamespace()).normalize_local_force)
        self.assertTrue(build_config(SimpleNamespace(config=str(profile))).normalize_local_force)

    def test_training_run_applies_the_profile_flags(self):
        """Each flag must reach the run: same seed and data, but other trained weights."""

        def trained_weights(*flags):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "corpus.txt").write_text(
                    "".join(f"Absatz {index:02d} beginnt hier und endet.\n\n" for index in range(40)), encoding="utf-8"
                )
                settings = [
                    "task: text",
                    "embedding_dim: 16",
                    "hidden_dim: 16",
                    "gravity_dim: 4",
                    "num_centers: 2",
                    "local_window: 4",
                    "epochs: 1",
                    "batch_size: 4",
                    "steps_per_epoch: 2",
                    "val_steps: 1",
                    "text_sequence_length: 16",
                    f"text_path: {str(root / 'corpus.txt')!r}",
                    f"output_root: {directory!r}",
                    *flags,
                ]
                (root / "tiny.yaml").write_text("\n".join(settings), encoding="utf-8")
                checkpoint = root / "tiny.pt"
                argv = ["train.py", "--config", str(root / "tiny.yaml"), "--checkpoint-path", str(checkpoint)]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    main()
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"]
            return torch.cat([value.flatten() for value in state.values()])

        baseline = trained_weights()

        self.assertTrue(torch.equal(trained_weights(), baseline))
        for flag in ("text_anchor_fraction: 1.0", "normalize_local_force: true"):
            with self.subTest(flag=flag):
                self.assertFalse(torch.equal(trained_weights(flag), baseline))

    def test_ncm_pair_targets_cover_all_whitespace_patterns_and_boundary_masks(self):
        vocab = ["\n", " ", "a", "b"]
        stoi = {ch: idx for idx, ch in enumerate(vocab)}
        whitespace_lookup = build_whitespace_lookup(vocab)

        self.assertEqual(whitespace_lookup.dtype, torch.bool)
        self.assertEqual(whitespace_lookup.tolist(), [True, True, False, False])

        # Two shifted sequences from raw texts "bab \na" and "b a  b".
        raw = torch.tensor(
            [
                [stoi[ch] for ch in "bab \na"],
                [stoi[ch] for ch in "b a  b"],
            ],
            dtype=torch.long,
        )
        targets = raw[:, 1:]
        target_mask = torch.ones_like(targets, dtype=torch.bool)

        pairs = build_ncm_pair_targets(targets, target_mask, whitespace_lookup, targets_are_aligned=True)

        self.assertTrue(torch.equal(pairs["first_targets"], targets))
        self.assertTrue(torch.equal(pairs["first_mask"], target_mask))
        # Last column stays valid for first char, but has no pair (never crosses row ends).
        self.assertTrue(pairs["first_mask"][:, -1].all().item())
        self.assertEqual(
            pairs["pair_mask"].tolist(),
            [
                [True, True, True, True, False],
                [True, True, True, True, False],
            ],
        )
        # Offset check: for prefix ending at inputs[:, t], second target is raw[:, t + 2].
        self.assertTrue(torch.equal(pairs["second_targets"][:, :-1], raw[:, 2:]))
        # Pattern encoding: 0=non-space+non-space, 1=non-space+space, 2=space+non-space, 3=space+space.
        self.assertEqual(
            pairs["coarse_targets"][:, :-1].tolist(),
            [
                [0, 1, 3, 2],
                [2, 1, 3, 2],
            ],
        )

        # Masking one target invalidates both pairs that include it.
        masked = target_mask.clone()
        masked[0, 2] = False
        masked_pairs = build_ncm_pair_targets(targets, masked, whitespace_lookup, targets_are_aligned=True)
        self.assertEqual(masked_pairs["pair_mask"][0].tolist(), [True, False, False, True, False])

    def test_ncm_pair_targets_produce_no_complete_pair_for_single_target(self):
        whitespace_lookup = build_whitespace_lookup([" ", "a"])
        targets = torch.tensor([[1], [0]], dtype=torch.long)
        target_mask = torch.ones_like(targets, dtype=torch.bool)

        pairs = build_ncm_pair_targets(targets, target_mask, whitespace_lookup, targets_are_aligned=True)

        self.assertEqual(tuple(pairs["second_targets"].shape), (2, 1))
        self.assertEqual(tuple(pairs["coarse_targets"].shape), (2, 1))
        self.assertTrue(pairs["first_mask"].all().item())
        self.assertFalse(pairs["pair_mask"].any().item())

    def test_ncm_model_selection_is_opt_in_and_text_only(self):
        profile = Path(__file__).resolve().parents[1] / "configs" / "cinderella.yaml"

        default_config = build_config(SimpleNamespace())
        cinderella_config = build_config(SimpleNamespace(config=str(profile)))
        self.assertFalse(default_config.use_ncm_blocks)
        self.assertEqual(cinderella_config.model, "nested_gravity")
        self.assertFalse(cinderella_config.use_ncm_blocks)

        ncm_config = build_config(SimpleNamespace(config=str(profile), model="nested_gravity_ncm"))
        self.assertEqual(ncm_config.model, "nested_gravity_ncm")
        self.assertEqual(ncm_config.task, "text")
        self.assertTrue(ncm_config.use_local_gravity)
        self.assertTrue(ncm_config.use_nesting)
        self.assertTrue(ncm_config.use_ncm_blocks)
        self.assertEqual(experiment_name(ncm_config), "nested_gravity_ncm_text_char")

        model = make_model(ncm_config)
        self.assertIsInstance(model, NestedGravitationalLM)
        self.assertTrue(model.use_ncm_blocks)

        for unsupported_task in ("copy", "associative_recall", "brackets", "specialist"):
            with self.subTest(task=unsupported_task):
                with self.assertRaisesRegex(ValueError, "text"):
                    build_config(SimpleNamespace(model="nested_gravity_ncm", task=unsupported_task))
                direct_config = ExperimentConfig(model="nested_gravity_ncm", task=unsupported_task, use_ncm_blocks=True)
                with self.assertRaisesRegex(ValueError, "text"):
                    make_model(direct_config)

    def test_existing_model_state_dict_loads_strictly_without_ncm_parameters(self):
        profile = Path(__file__).resolve().parents[1] / "configs" / "cinderella.yaml"
        config = build_config(SimpleNamespace(config=str(profile)))
        legacy_dict = config.to_dict()
        legacy_dict.pop("use_ncm_blocks")

        restored_config = ExperimentConfig(**legacy_dict)
        self.assertFalse(restored_config.use_ncm_blocks)

        source = make_model(restored_config)
        state = source.state_dict()
        self.assertFalse(any(key.startswith(("coarse_", "second_output_projection")) for key in state))

        reloaded = make_model(restored_config)
        reloaded.load_state_dict(state, strict=True)


if __name__ == "__main__":
    unittest.main()
