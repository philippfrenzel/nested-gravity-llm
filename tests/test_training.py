import contextlib
import io
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import evaluate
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
    ncm_block_metrics,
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

    def test_ncm_block_loss_matches_manual_cross_entropies_and_skips_missing_pairs(self):
        set_seed(42)
        vocab = [" ", "a", "b"]
        stoi = {ch: idx for idx, ch in enumerate(vocab)}
        whitespace_lookup = build_whitespace_lookup(vocab)
        model = NestedGravitationalLM(
            vocab_size=3,
            embedding_dim=16,
            hidden_dim=16,
            gravity_dim=4,
            num_centers=2,
            local_window=4,
            use_ncm_blocks=True,
        )

        # Shifted targets cover all four whitespace patterns: 0 (ab), 1 (b ), 3 (  ), 2 ( a).
        inputs = torch.tensor([[0, 1, 2, 0, 0], [1, 0, 1, 2, 0]], dtype=torch.long)
        targets = torch.tensor(
            [
                [stoi[ch] for ch in "ab  a"],
                [stoi[ch] for ch in " a ab"],
            ],
            dtype=torch.long,
        )
        target_mask = torch.ones_like(targets, dtype=torch.bool)
        expected_coarse = torch.tensor([[0, 1, 3, 2], [2, 1, 2, 0]], dtype=torch.long)

        block_outputs = model.forward_block(inputs)
        metrics = ncm_block_metrics(block_outputs, targets, target_mask, whitespace_lookup, targets_are_aligned=True)

        manual_first = F.cross_entropy(block_outputs["first_logits"].reshape(-1, 3), targets.reshape(-1))
        manual_coarse = F.cross_entropy(block_outputs["coarse_logits"][:, :-1].reshape(-1, 4), expected_coarse.reshape(-1))
        manual_second = F.cross_entropy(block_outputs["second_logits"][:, :-1].reshape(-1, 3), targets[:, 1:].reshape(-1))
        manual_coarse_acc = (block_outputs["coarse_logits"][:, :-1].argmax(dim=-1) == expected_coarse).float().mean().item()
        manual_second_acc = (block_outputs["second_logits"][:, :-1].argmax(dim=-1) == targets[:, 1:]).float().mean().item()

        self.assertTrue(torch.allclose(metrics["loss"], manual_first, atol=1e-6))
        self.assertTrue(torch.allclose(metrics["coarse_loss"], manual_coarse, atol=1e-6))
        self.assertTrue(torch.allclose(metrics["second_char_loss"], manual_second, atol=1e-6))
        self.assertTrue(torch.allclose(metrics["total_loss"], manual_first + manual_coarse + manual_second, atol=1e-6))
        self.assertAlmostEqual(metrics["coarse_accuracy"], manual_coarse_acc, places=6)
        self.assertAlmostEqual(metrics["second_char_accuracy"], manual_second_acc, places=6)

        single_outputs = model.forward_block(inputs[:, :1])
        single_metrics = ncm_block_metrics(
            single_outputs,
            targets[:, :1],
            target_mask[:, :1],
            whitespace_lookup,
            targets_are_aligned=True,
        )
        manual_single = F.cross_entropy(single_outputs["first_logits"].reshape(-1, 3), targets[:, :1].reshape(-1))
        self.assertTrue(torch.allclose(single_metrics["loss"], manual_single, atol=1e-6))
        self.assertTrue(torch.allclose(single_metrics["total_loss"], manual_single, atol=1e-6))
        self.assertEqual(single_metrics["coarse_loss"].item(), 0.0)
        self.assertEqual(single_metrics["second_char_loss"].item(), 0.0)
        self.assertEqual(single_metrics["coarse_accuracy"], 0.0)
        self.assertEqual(single_metrics["second_char_accuracy"], 0.0)

    def test_ncm_training_step_has_finite_gradients_and_updates_both_stages(self):
        set_seed(42)
        dataset = CharacterTextDataset.from_path(None, sequence_length=16, seed=42)
        whitespace_lookup = build_whitespace_lookup(dataset.tokenizer.vocab)
        model = NestedGravitationalLM(
            vocab_size=len(dataset.tokenizer.vocab),
            embedding_dim=16,
            hidden_dim=16,
            gravity_dim=4,
            num_centers=2,
            local_window=4,
            use_ncm_blocks=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        batch = dataset.sample_batch("train", batch_size=4, step=0)

        before_coarse_head = model.coarse_head.weight.detach().clone()
        before_coarse_embedding = model.coarse_embedding.weight.detach().clone()
        before_first_head = model.output_projection.weight.detach().clone()
        before_second_head = model.second_output_projection.weight.detach().clone()

        block_outputs = model.forward_block(batch["inputs"])
        used_codes = sorted(set(block_outputs["predicted_coarse"].reshape(-1).tolist()))
        metrics = ncm_block_metrics(
            block_outputs,
            batch["targets"],
            batch["target_mask"],
            whitespace_lookup,
            targets_are_aligned=batch["targets_are_aligned"],
        )

        self.assertTrue(torch.isfinite(metrics["total_loss"]).item())
        optimizer.zero_grad(set_to_none=True)
        metrics["total_loss"].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None))
        optimizer.step()

        self.assertFalse(torch.equal(model.coarse_head.weight, before_coarse_head))
        self.assertFalse(torch.equal(model.output_projection.weight, before_first_head))
        self.assertFalse(torch.equal(model.second_output_projection.weight, before_second_head))
        self.assertTrue(len(used_codes) > 0)
        for code in used_codes:
            self.assertFalse(
                torch.equal(model.coarse_embedding.weight[code], before_coarse_embedding[code]),
                msg=f"used coarse embedding row {code} was not updated",
            )

    def test_ncm_training_checkpoint_reload_and_evaluate_report_separated_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "".join(f"Absatz {index:02d} beginnt hier und endet.\n\n" for index in range(40)),
                encoding="utf-8",
            )
            config_path = root / "ncm.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "seed: 42",
                        "task: text",
                        "embedding_dim: 16",
                        "hidden_dim: 16",
                        "gravity_dim: 4",
                        "num_centers: 2",
                        "local_window: 4",
                        "learning_rate: 0.01",
                        "epochs: 2",
                        "batch_size: 4",
                        "steps_per_epoch: 2",
                        "val_steps: 1",
                        "text_sequence_length: 16",
                        f"text_path: {str(corpus)!r}",
                        f"output_root: {directory!r}",
                    ]
                ),
                encoding="utf-8",
            )
            checkpoint = root / "ncm.pt"
            train_argv = [
                "train.py",
                "--config",
                str(config_path),
                "--model",
                "nested_gravity_ncm",
                "--checkpoint-path",
                str(checkpoint),
            ]
            with mock.patch.object(sys, "argv", train_argv), contextlib.redirect_stdout(io.StringIO()):
                main()

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["config"]["model"], "nested_gravity_ncm")
            self.assertTrue(payload["config"]["use_ncm_blocks"])

            summary = json.loads((root / "metrics" / "nested_gravity_ncm_text_char.json").read_text(encoding="utf-8"))
            val_losses = [row["validation_loss"] for row in summary["history"]]
            self.assertEqual(summary["best_validation_loss"], min(val_losses))
            self.assertEqual(summary["best_epoch"], val_losses.index(min(val_losses)) + 1)
            for row in summary["history"]:
                for key in (
                    "train_loss",
                    "validation_loss",
                    "train_accuracy",
                    "validation_accuracy",
                    "train_coarse_loss",
                    "validation_coarse_loss",
                    "train_coarse_accuracy",
                    "validation_coarse_accuracy",
                    "train_second_char_loss",
                    "validation_second_char_loss",
                    "train_second_char_accuracy",
                    "validation_second_char_accuracy",
                    "train_ncm_total_loss",
                    "validation_ncm_total_loss",
                ):
                    self.assertIn(key, row)
                    self.assertTrue(math.isfinite(row[key]), msg=key)

            eval_stdout = io.StringIO()
            eval_argv = ["evaluate.py", "--checkpoint", str(checkpoint), "--task", "text", "--split", "val"]
            with mock.patch.object(sys, "argv", eval_argv), contextlib.redirect_stdout(eval_stdout):
                evaluate.main()

            eval_metrics = json.loads(eval_stdout.getvalue())
            saved_eval = json.loads(
                (root / "metrics" / "nested_gravity_ncm_text_char_val_evaluation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(eval_metrics, saved_eval)
            for key in (
                "loss",
                "accuracy",
                "perplexity",
                "bits_per_character",
                "coarse_loss",
                "coarse_accuracy",
                "second_char_loss",
                "second_char_accuracy",
                "ncm_total_loss",
            ):
                self.assertIn(key, eval_metrics)
                self.assertTrue(math.isfinite(eval_metrics[key]), msg=key)
            self.assertGreaterEqual(eval_metrics["coarse_accuracy"], 0.0)
            self.assertLessEqual(eval_metrics["coarse_accuracy"], 1.0)
            self.assertGreaterEqual(eval_metrics["second_char_accuracy"], 0.0)
            self.assertLessEqual(eval_metrics["second_char_accuracy"], 1.0)
            self.assertAlmostEqual(eval_metrics["loss"], summary["best_validation_loss"], places=5)

            # Plain text model evaluation stays free of NCM-only keys.
            plain_config = build_config(SimpleNamespace(config=str(config_path)))
            plain_dataset = CharacterTextDataset.from_path(str(corpus), sequence_length=16, seed=42)
            plain_config.vocab_size = len(plain_dataset.tokenizer.vocab)
            plain_metrics = train_or_eval_epoch(plain_config, make_model(plain_config), None, "val", plain_dataset)
            self.assertNotIn("coarse_accuracy", plain_metrics)
            self.assertNotIn("second_char_accuracy", plain_metrics)


if __name__ == "__main__":
    unittest.main()
