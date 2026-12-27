"""Chat tests against a checkpoint that train.py writes into a temporary directory."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import train
from chat_app import TextGenerator

CORPUS = Path(__file__).resolve().parents[1] / "data" / "cinderella_expanded.txt"


class ChatApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config_path = root / "tiny.yaml"
        config_path.write_text(
            "\n".join(
                [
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
                    f"text_path: '{CORPUS}'",
                    f"output_root: '{root}'",
                ]
            ),
            encoding="utf-8",
        )
        cls.checkpoint = root / "tiny.pt"
        argv = ["train.py", "--config", str(config_path), "--checkpoint-path", str(cls.checkpoint)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            train.main()

    def test_text_checkpoint_generates_known_characters(self):
        generator = TextGenerator(self.checkpoint, temperature=0.8, max_new_tokens=4)
        completion = generator.generate("Der ")

        self.assertEqual(len(completion), 4)
        self.assertTrue(set(completion).issubset(set(generator.tokenizer.vocab)))

    def test_reloading_reproduces_top_one_completion(self):
        completions = [
            TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=16, top_k=1).generate("Es war einmal")
            for _ in range(2)
        ]

        self.assertEqual(completions[0], completions[1])

    def test_rejects_characters_outside_training_vocabulary(self):
        generator = TextGenerator(self.checkpoint, temperature=0.8, max_new_tokens=1)

        with self.assertRaisesRegex(ValueError, "Unsupported characters"):
            generator.generate("hello @")


if __name__ == "__main__":
    unittest.main()
