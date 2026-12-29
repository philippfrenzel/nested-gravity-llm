"""Tests for the question mode of the chat."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import torch

from chat_app import TextGenerator, make_handler
from tests.specialist_support import FAIRY_TALES_CORPUS, FAIRY_TALES_DATA_DIR, train_tiny


class SpecialistChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.checkpoint = train_tiny(cls.root)

    def generator(self, max_new_tokens=12):
        return TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=max_new_tokens, top_k=1)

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

    def test_answer_stops_at_the_end_mark_and_contains_only_the_answer(self):
        generator = self.generator()
        dataset = generator.dataset
        answer = dataset.tokenizer.encode("Ja.")
        patch, contexts = self.force(generator, answer + [dataset.end_id, *answer])

        with patch:
            completion = generator.generate("Wer?")

        self.assertEqual(completion, "Ja.")
        self.assertEqual(len(contexts), 4)
        self.assertEqual(contexts[0], dataset.encode_question("Wer?"))

    def test_answer_is_cut_after_the_maximum_number_of_new_characters(self):
        generator = self.generator(max_new_tokens=3)
        patch, _ = self.force(generator, generator.dataset.tokenizer.encode("abcdef"))

        with patch:
            self.assertEqual(generator.generate("Wer?"), "abc")

    def test_internal_separator_is_never_part_of_the_answer(self):
        generator = self.generator(max_new_tokens=5)

        def only_separator(context):
            logits = torch.zeros(1, context.size(1), generator.config.vocab_size)
            logits[0, -1, generator.dataset.separator_id] = 100.0
            logits[0, -1, generator.dataset.end_id] = 1.0
            return logits

        with mock.patch.object(generator, "model", only_separator):
            self.assertEqual(generator.generate("Wer?"), "")

    def test_each_question_is_answered_on_its_own(self):
        generator = self.generator()
        first = generator.generate("Wer fand den Schuh?")
        generator.generate("Wo fand der Ball statt?")

        self.assertEqual(generator.generate("Wer fand den Schuh?"), first)

    def test_unknown_characters_and_long_questions_are_rejected(self):
        generator = self.generator()

        with self.assertRaisesRegex(ValueError, "Zeichen.*'§'"):
            generator.generate("Wer § ?")
        with self.assertRaisesRegex(ValueError, "zu lang"):
            generator.generate("Wer " * 100)
        with self.assertRaisesRegex(ValueError, "Frage"):
            generator.generate("")

    def test_rejects_invalid_context_before_calling_model(self):
        generator = self.generator()
        invalid_contexts = [
            None,
            "Ja.",
            ["Ja."],
            2,
            False,
            {},
            {"topic": "Cinderella"},
            {"allowed_characters": ""},
            {"allowed_characters": None},
            {"allowed_characters": ["J", "a"]},
            {"allowed_characters": "Ja§"},
            {"max_new_tokens": None},
            {"max_new_tokens": True},
            {"max_new_tokens": False},
            {"max_new_tokens": 0},
            {"max_new_tokens": -1},
            {"max_new_tokens": 1.5},
            {"max_new_tokens": 2.0},
            {"max_new_tokens": "2"},
            {"allowed_characters": "Ja.", "max_new_tokens": 0},
            {"allowed_characters": "", "max_new_tokens": 2},
            {"allowed_characters": "Ja§", "max_new_tokens": 2},
            {"allowed_characters": "Ja.", "unknown": True},
        ]
        model_spy = mock.Mock(side_effect=AssertionError("model must not be called for invalid context"))

        with mock.patch.object(generator, "model", model_spy):
            for bad_context in invalid_contexts:
                with self.subTest(context=bad_context):
                    with self.assertRaises(ValueError):
                        generator.generate("Wer?", context=bad_context)

        model_spy.assert_not_called()

    def test_context_max_new_tokens_bounds_specialist_answer_and_respects_existing_limits(self):
        generator = self.generator(max_new_tokens=5)
        forced = generator.dataset.tokenizer.encode("abcdefg")

        patch_short, contexts_short = self.force(generator, forced)
        with patch_short:
            short = generator.generate("Wer?", context={"max_new_tokens": 2})

        patch_high, contexts_high = self.force(generator, forced)
        with patch_high:
            capped = generator.generate("Wer?", context={"max_new_tokens": 9})

        patch_default, contexts_default = self.force(generator, forced)
        with patch_default:
            default = generator.generate("Wer?")

        self.assertEqual(short, "ab")
        self.assertEqual(len(contexts_short), 2)
        self.assertEqual(capped, "abcde")
        self.assertEqual(len(contexts_high), 5)
        self.assertEqual(default, "abcde")
        self.assertEqual(len(contexts_default), 5)

        # Question "Wer?" (4 chars) + separator = 5 tokens; max_sequence_length=8 leaves room for 3 chars.
        tight_generator = self.generator(max_new_tokens=10)
        with mock.patch.object(tight_generator.config, "max_sequence_length", 8):
            patch_tight_short, contexts_tight_short = self.force(tight_generator, forced)
            with patch_tight_short:
                tight_short = tight_generator.generate("Wer?", context={"max_new_tokens": 2})

            patch_tight_high, contexts_tight_high = self.force(tight_generator, forced)
            with patch_tight_high:
                tight_capped = tight_generator.generate("Wer?", context={"max_new_tokens": 5})

            patch_tight_default, contexts_tight_default = self.force(tight_generator, forced)
            with patch_tight_default:
                tight_default = tight_generator.generate("Wer?")

        self.assertEqual(tight_short, "ab")
        self.assertEqual(len(contexts_tight_short), 2)
        self.assertEqual(tight_capped, "abc")
        self.assertEqual(len(contexts_tight_high), 3)
        self.assertEqual(tight_default, "abc")
        self.assertEqual(len(contexts_tight_default), 3)

    def test_context_allowed_characters_enforces_rules_and_keeps_control_tokens(self):
        for top_k in (1, 10):
            with self.subTest(top_k=top_k):
                generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=5, top_k=top_k)
                dataset = generator.dataset
                stoi = dataset.tokenizer.stoi

                def hostile_model(context):
                    logits = torch.full((1, context.size(1), generator.config.vocab_size), -10.0)
                    logits[0, -1, dataset.separator_id] = 200.0
                    logits[0, -1, stoi["e"]] = 100.0
                    logits[0, -1, stoi["j"]] = 90.0
                    logits[0, -1, stoi["J"]] = 2.0
                    logits[0, -1, stoi["a"]] = 1.5
                    logits[0, -1, stoi["."]] = 1.0
                    logits[0, -1, stoi["N"]] = 2.0
                    logits[0, -1, stoi["i"]] = 1.5
                    logits[0, -1, stoi["n"]] = 1.0
                    logits[0, -1, stoi[" "]] = 1.0
                    logits[0, -1, dataset.end_id] = -20.0
                    return logits

                with mock.patch.object(generator, "model", hostile_model):
                    only_ja = generator.generate("Wer?", context={"allowed_characters": "Ja."})
                    only_nin = generator.generate("Wer?", context={"allowed_characters": "Nin"})
                    case_and_space = generator.generate("Wer?", context={"allowed_characters": "J "})
                    example = generator.generate(
                        "Wer?", context={"allowed_characters": "Ja.", "max_new_tokens": 2}
                    )
                    unconstrained = generator.generate("Wer?")

                self.assertEqual(len(only_ja), 5)
                self.assertTrue(set(only_ja).issubset(set("Ja.")))
                self.assertEqual(len(only_nin), 5)
                self.assertTrue(set(only_nin).issubset(set("Nin")))
                self.assertEqual(len(case_and_space), 5)
                self.assertTrue(set(case_and_space).issubset({"J", " "}))
                self.assertLessEqual(len(example), 2)
                self.assertEqual(len(example), 2)
                self.assertTrue(set(example).issubset(set("Ja.")))
                self.assertEqual(unconstrained, "eeeee")
                if top_k == 1:
                    self.assertEqual(example, "JJ")

    def test_context_allowed_characters_still_allows_specialist_end_mark(self):
        generator = self.generator(max_new_tokens=5)
        dataset = generator.dataset
        stoi = dataset.tokenizer.stoi
        calls = []

        def stop_after_one(context):
            calls.append(context[0].tolist())
            logits = torch.full((1, context.size(1), generator.config.vocab_size), -10.0)
            logits[0, -1, dataset.separator_id] = 200.0
            logits[0, -1, stoi["e"]] = 100.0
            if len(calls) == 1:
                logits[0, -1, stoi["J"]] = 5.0
                logits[0, -1, dataset.end_id] = 1.0
            else:
                logits[0, -1, dataset.end_id] = 5.0
                logits[0, -1, stoi["a"]] = 1.0
            return logits

        with mock.patch.object(generator, "model", stop_after_one):
            answer = generator.generate("Wer?", context={"allowed_characters": "Ja.", "max_new_tokens": 5})

        self.assertEqual(answer, "J")
        self.assertEqual(len(calls), 2)

    def test_changed_training_data_is_rejected(self):
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        payload["vocab"] = [*payload["vocab"][:-1], "§"]
        changed = self.root / "changed.pt"
        torch.save(payload, changed)

        with self.assertRaisesRegex(ValueError, "inventory"):
            TextGenerator(changed, temperature=0.2, max_new_tokens=4)

    def test_page_shows_question_mode_and_api_answers(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.generator()))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"

        with urllib.request.urlopen(url + "/") as response:
            page = response.read().decode("utf-8")
        request = urllib.request.Request(url + "/api/generate", data=json.dumps({"prompt": "Wer?"}).encode())
        with urllib.request.urlopen(request) as response:
            answer = json.loads(response.read())

        self.assertIn("Fragemodus", page)
        self.assertIn("Cinderella - Erste Erzählung", page)
        self.assertNotIn("Rotkäppchen", page)
        self.assertNotIn("Fortsetzung", page)
        self.assertEqual(set(answer), {"completion"})
        with self.assertRaises(urllib.error.HTTPError) as rejected:
            bad = urllib.request.Request(url + "/api/generate", data=json.dumps({"prompt": "§"}).encode())
            urllib.request.urlopen(bad)
        self.addCleanup(rejected.exception.close)
        self.assertEqual(rejected.exception.code, 400)

    def test_api_forwards_context_rules_rejects_invalid_context_and_keeps_requests_stateless(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=5, top_k=1)
        dataset = generator.dataset
        stoi = dataset.tokenizer.stoi

        def biased_model(context):
            logits = torch.full((1, context.size(1), generator.config.vocab_size), -10.0)
            logits[0, -1, dataset.separator_id] = 200.0
            logits[0, -1, stoi["e"]] = 100.0
            logits[0, -1, stoi["J"]] = 3.0
            logits[0, -1, stoi["a"]] = 2.0
            logits[0, -1, stoi["."]] = 1.0
            logits[0, -1, stoi["N"]] = 3.0
            logits[0, -1, stoi["i"]] = 2.0
            logits[0, -1, stoi["n"]] = 1.0
            logits[0, -1, dataset.end_id] = -20.0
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
                return response.status, json.loads(response.read())

        def post_bad(payload):
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                urllib.request.urlopen(request)
            self.addCleanup(rejected.exception.close)
            return rejected.exception.code, json.loads(rejected.exception.read())

        with mock.patch.object(generator, "model", biased_model), mock.patch.object(
            generator, "generate", wraps=generator.generate
        ) as spy:
            status_1, body_1 = post(
                {"prompt": "Wer?", "context": {"allowed_characters": "Ja.", "max_new_tokens": 2}}
            )
            status_2, body_2 = post({"prompt": "Wer?", "context": {"allowed_characters": "Nin"}})
            status_3, body_3 = post({"prompt": "Wer?", "context": {"max_new_tokens": 1}})

            invalid_payloads = [
                {"prompt": "Wer?", "context": None},
                {"prompt": "Wer?", "context": {}},
                {"prompt": "Wer?", "context": {"unknown": 1}},
                {"prompt": "Wer?", "context": {"allowed_characters": "Ja§"}},
                {"prompt": "Wer?", "context": {"max_new_tokens": True}},
                {"prompt": "Wer?", "context": {"max_new_tokens": 0}},
            ]
            bad_responses = [post_bad(payload) for payload in invalid_payloads]

            status_plain, body_plain = post({"prompt": "Wer?"})

        self.assertEqual(status_1, 200)
        self.assertEqual(set(body_1), {"completion"})
        self.assertEqual(body_1["completion"], "JJ")
        self.assertLessEqual(len(body_1["completion"]), 2)
        self.assertTrue(set(body_1["completion"]).issubset(set("Ja.")))

        self.assertEqual(status_2, 200)
        self.assertEqual(set(body_2), {"completion"})
        self.assertEqual(body_2["completion"], "NNNNN")

        self.assertEqual(status_3, 200)
        self.assertEqual(set(body_3), {"completion"})
        self.assertEqual(body_3["completion"], "e")

        for code, error_body in bad_responses:
            self.assertEqual(code, 400)
            self.assertEqual(set(error_body), {"error"})
            self.assertTrue(error_body["error"])

        self.assertEqual(status_plain, 200)
        self.assertEqual(set(body_plain), {"completion"})
        self.assertEqual(body_plain["completion"], "eeeee")

        self.assertTrue(all(call.args == ("Wer?",) for call in spy.call_args_list))
        self.assertEqual(spy.call_args_list[-1].kwargs, {})


class FairyTalesChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.checkpoint = train_tiny(cls.root, data_dir=FAIRY_TALES_DATA_DIR, corpus=FAIRY_TALES_CORPUS)

    def serve(self, generator):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(generator))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_page_describes_both_fairy_tales_and_question_hint(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=8, top_k=1)
        url = self.serve(generator)

        with urllib.request.urlopen(url + "/") as response:
            page = response.read().decode("utf-8")

        self.assertIn("Fragemodus", page)
        self.assertIn("Cinderella - Erste Erzählung", page)
        self.assertIn("Rotkäppchen - Nacherzählung", page)
        self.assertIn("Cinderella oder Rotkäppchen", page)
        self.assertNotIn("Fortsetzung", page)

    def test_alternating_questions_over_http_are_stateless_and_pass_only_question_text(self):
        generator = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=8, top_k=1)
        url = self.serve(generator)
        q_cinderella = "Wer leistet dem bedrängten Mädchen im Märchen Cinderella Beistand?"
        q_rotkaeppchen = "Wer leistet dem bedrängten Mädchen im Märchen Rotkäppchen Beistand?"

        def post(question):
            request = urllib.request.Request(
                url + "/api/generate",
                data=json.dumps({"prompt": question}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                return json.loads(response.read())["completion"]

        with mock.patch.object(generator, "generate", wraps=generator.generate) as spy:
            first = post(q_cinderella)
            second = post(q_rotkaeppchen)
            third = post(q_cinderella)

        self.assertEqual([call.args for call in spy.call_args_list], [(q_cinderella,), (q_rotkaeppchen,), (q_cinderella,)])
        self.assertIsInstance(second, str)
        self.assertEqual(first, third)


class TextPageTests(unittest.TestCase):
    def test_text_checkpoints_keep_the_previous_page(self):
        from chat_app import PAGE, page_for

        self.assertEqual(page_for("text"), PAGE)
        self.assertIn("Zeichenbasierte Fortsetzung", PAGE)


if __name__ == "__main__":
    unittest.main()
