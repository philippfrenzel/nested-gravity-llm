"""Chat tests against a checkpoint that train.py writes into a temporary directory."""

import contextlib
import io
import json
import pickle
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import torch

import train
from chat_app import TextGenerator, make_handler

CORPUS = Path(__file__).resolve().parents[1] / "data" / "cinderella_expanded.txt"


class CodeOnLoad:
    """Pickles to a call that creates `marker`, standing in for a tampered checkpoint."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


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

    def force(self, generator, token_ids):
        """Make the model emit `token_ids` one after another, recording its contexts."""
        contexts = []
        queue = list(token_ids)

        def fake(context):
            contexts.append(context[0].tolist())
            logits = torch.zeros(1, context.size(1), generator.config.vocab_size)
            logits[0, -1, queue.pop(0) if queue else 0] = 1.0
            return logits

        return mock.patch.object(generator, "model", fake), contexts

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

    def test_loading_a_tampered_checkpoint_does_not_run_its_code(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed"
            tampered = Path(directory) / "tampered.pt"
            payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            torch.save({**payload, "extra": CodeOnLoad(marker)}, tampered)

            with contextlib.suppress(pickle.UnpicklingError):
                TextGenerator(tampered, temperature=0.2, max_new_tokens=1)

            self.assertFalse(marker.exists(), "loading the checkpoint executed code from the file")

    def test_rejects_characters_outside_training_vocabulary(self):
        generator = TextGenerator(self.checkpoint, temperature=0.8, max_new_tokens=1)

        with self.assertRaisesRegex(ValueError, "Unsupported characters"):
            generator.generate("hello @")

    def test_rejects_invalid_context_before_calling_model(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=4, top_k=1)
        invalid_contexts = [
            None,
            "Der",
            ["Der"],
            4,
            True,
            {},
            {"unknown": 1},
            {"allowed_characters": ""},
            {"allowed_characters": None},
            {"allowed_characters": ["D", "e"]},
            {"allowed_characters": "Der@"},
            {"max_new_tokens": None},
            {"max_new_tokens": True},
            {"max_new_tokens": False},
            {"max_new_tokens": 0},
            {"max_new_tokens": -3},
            {"max_new_tokens": 1.5},
            {"max_new_tokens": 2.0},
            {"max_new_tokens": "2"},
            {"allowed_characters": "Der ", "max_new_tokens": 0},
            {"allowed_characters": "Der@", "max_new_tokens": 2},
            {"max_new_tokens": 2, "extra": "x"},
        ]
        model_spy = mock.Mock(side_effect=AssertionError("model must not be called for invalid context"))

        with mock.patch.object(generator, "model", model_spy):
            for bad_context in invalid_contexts:
                with self.subTest(context=bad_context):
                    with self.assertRaises(ValueError):
                        generator.generate("Der ", context=bad_context)

        model_spy.assert_not_called()

    def test_context_max_new_tokens_bounds_text_generation_per_request(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=5, top_k=1)
        forced = generator.tokenizer.encode("abcdefg")

        with mock.patch.object(generator.config, "max_sequence_length", 5):
            patch_short, contexts_short = self.force(generator, forced)
            with patch_short:
                short = generator.generate("Der ", context={"max_new_tokens": 2})

            patch_high, contexts_high = self.force(generator, forced)
            with patch_high:
                capped = generator.generate("Der ", context={"max_new_tokens": 9})

            patch_default, contexts_default = self.force(generator, forced)
            with patch_default:
                default = generator.generate("Der ")

        self.assertEqual(short, "ab")
        self.assertEqual(len(contexts_short), 2)
        self.assertEqual(capped, "abcde")
        self.assertEqual(len(contexts_high), 5)
        self.assertTrue(all(len(ctx) <= 5 for ctx in contexts_high))
        self.assertEqual(len(contexts_high[-1]), 5)
        self.assertEqual(default, "abcde")
        self.assertEqual(len(contexts_default), 5)

    def test_context_allowed_characters_masks_forbidden_logits_across_top_k(self):
        for top_k in (1, 10):
            with self.subTest(top_k=top_k):
                generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=4, top_k=top_k)
                stoi = generator.tokenizer.stoi

                def biased_model(context):
                    logits = torch.zeros(1, context.size(1), generator.config.vocab_size)
                    logits[0, -1, stoi["e"]] = 100.0
                    logits[0, -1, stoi["a"]] = 2.0
                    logits[0, -1, stoi["b"]] = 1.0
                    logits[0, -1, stoi["D"]] = 2.0
                    logits[0, -1, stoi[" "]] = 1.0
                    return logits

                with mock.patch.object(generator, "model", biased_model):
                    only_ab = generator.generate("Der ", context={"allowed_characters": "ab"})
                    only_d_space = generator.generate("Der ", context={"allowed_characters": "D "})
                    limited = generator.generate("Der ", context={"allowed_characters": "ab", "max_new_tokens": 2})
                    unconstrained = generator.generate("Der ")

                self.assertEqual(len(only_ab), 4)
                self.assertTrue(set(only_ab).issubset({"a", "b"}))
                self.assertEqual(len(only_d_space), 4)
                self.assertTrue(set(only_d_space).issubset({"D", " "}))
                self.assertEqual(len(limited), 2)
                self.assertTrue(set(limited).issubset({"a", "b"}))
                self.assertEqual(unconstrained, "eeee")
                if top_k == 1:
                    self.assertEqual(only_ab, "aaaa")
                    self.assertEqual(only_d_space, "DDDD")
                    self.assertEqual(limited, "aa")

    def test_http_api_forwards_text_context_and_rejects_invalid_context(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=4, top_k=1)
        stoi = generator.tokenizer.stoi

        def biased_model(context):
            logits = torch.zeros(1, context.size(1), generator.config.vocab_size)
            logits[0, -1, stoi["e"]] = 100.0
            logits[0, -1, stoi["a"]] = 2.0
            return logits

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(generator))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/api/generate"

        def post(payload):
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                return json.loads(response.read())

        with mock.patch.object(generator, "model", biased_model):
            bounded = post({"prompt": "Der ", "context": {"allowed_characters": "a", "max_new_tokens": 2}})
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                post({"prompt": "Der ", "context": None})
            self.addCleanup(rejected.exception.close)
            error_body = json.loads(rejected.exception.read())
            plain = post({"prompt": "Der "})

        self.assertEqual(bounded, {"completion": "aa"})
        self.assertEqual(rejected.exception.code, 400)
        self.assertEqual(set(error_body), {"error"})
        self.assertEqual(plain, {"completion": "eeee"})


if __name__ == "__main__":
    unittest.main()
