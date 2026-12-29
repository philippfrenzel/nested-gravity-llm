"""Tests for evaluating, visualizing and reporting a specialist checkpoint."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

import evaluate
import report
import visualize
from chat_app import TextGenerator
from tests.specialist_support import DATA_DIR, FAIRY_TALES_CORPUS, FAIRY_TALES_DATA_DIR, train_tiny

matplotlib.use("Agg")


def run(module, *args):
    with mock.patch.object(sys, "argv", [f"{module.__name__}.py", *args]), contextlib.redirect_stdout(io.StringIO()) as out:
        module.main()
    return out.getvalue()


class SpecialistEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.checkpoint = train_tiny(cls.root)
        # A barely trained model never emits the end mark, so keep the answers short here.
        with mock.patch.dict(evaluate.ANSWER_SETTINGS, max_new_tokens=6):
            cls.printed = json.loads(
                run(evaluate, "--checkpoint", str(cls.checkpoint), "--task", "specialist", "--split", "test")
            )
        path = cls.root / "metrics" / "nested_gravity_specialist_qa_test_evaluation.json"
        cls.saved = json.loads(path.read_text(encoding="utf-8"))

    def test_output_lists_every_question_with_reference_source_and_answer(self):
        pairs = [json.loads(line) for line in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()]

        self.assertEqual(self.printed, self.saved)
        self.assertTrue(math.isfinite(self.saved["loss"]))
        self.assertEqual(
            [(item["question"], item["reference"], item["source"]) for item in self.saved["answers"]],
            [(pair["question"], pair["answer"], pair["source"]) for pair in pairs],
        )
        self.assertNotIn("summary", self.saved)

    def test_answers_use_the_fixed_generation_settings(self):
        self.assertEqual(evaluate.ANSWER_SETTINGS, {"top_k": 1, "temperature": 0.2, "max_new_tokens": 128})

    def test_a_reloaded_chat_gives_the_same_answers(self):
        chat = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=6, top_k=1)

        for item in self.saved["answers"]:
            self.assertEqual(chat.generate(item["question"]), item["answer"])

    def test_only_the_question_reaches_generation(self):
        with mock.patch.object(TextGenerator, "generate", autospec=True, return_value="x") as generate:
            run(evaluate, "--checkpoint", str(self.checkpoint), "--split", "val")

        asked = [call.args[1] for call in generate.call_args_list]
        pairs = [json.loads(line) for line in (DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(asked, [pair["question"] for pair in pairs])

    def test_visualize_and_report_process_the_run(self):
        run(visualize, "--checkpoint", str(self.checkpoint))
        run(report, "--output-root", str(self.root))

        self.assertTrue((self.root / "plots" / "loss_curve.png").exists())
        page = (self.root / "report.html").read_text(encoding="utf-8")
        self.assertIn("nested_gravity_specialist_qa", page)
        self.assertNotIn("beste Copy-Messung", page)


class FairyTalesEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.checkpoint = train_tiny(cls.root, data_dir=FAIRY_TALES_DATA_DIR, corpus=FAIRY_TALES_CORPUS)

    def test_verdicts_and_summary_counts_cover_hits_confusions_mixed_abstentions_and_other_errors(self):
        pairs = [json.loads(line) for line in (FAIRY_TALES_DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()]
        scripted = [
            ("Die gute Fee.", "correct"),
            ("Der Wolf.", "cross_story_confusion"),
            ("Im Schloss und im Wald.", "cross_story_confusion"),
            ("Das weiß ich nicht.", "false_abstention"),
            ("Die Stiefmutter.", "other_error"),
            ("Das weiß ich nicht.", "correct_abstention"),
            ("Kuchen und Wein.", "cross_story_confusion"),
            ("Der Jäger.", "correct"),
            ("Die Stiefmutter.", "cross_story_confusion"),
            ("Das weiß ich nicht.", "false_abstention"),
            ("Unklare Ausgabe.", "other_error"),
            ("Kuchen und Wein.", "correct"),
            ("Das weiß ich nicht, vielleicht aus einem Kürbis.", "cross_story_confusion"),
            ("Der Jäger.", "other_error"),
        ]
        by_question = {pair["question"]: output for pair, (output, _) in zip(pairs, scripted)}

        with mock.patch.object(TextGenerator, "generate", autospec=True, side_effect=lambda _self, q: by_question[q]):
            printed = json.loads(
                run(evaluate, "--checkpoint", str(self.checkpoint), "--task", "specialist", "--split", "test")
            )

        path = self.root / "metrics" / "nested_gravity_specialist_qa_test_evaluation.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(printed, saved)
        self.assertEqual(len(saved["answers"]), 14)

        for item, pair, (expected_output, expected_verdict) in zip(saved["answers"], pairs, scripted):
            self.assertEqual(item["story"], pair["story"])
            self.assertEqual(item["question"], pair["question"])
            self.assertEqual(item["reference"], pair["answer"])
            self.assertEqual(item["source"], pair["source"])
            self.assertEqual(item["answer"], expected_output)
            self.assertEqual(item["verdict"], expected_verdict)

        self.assertEqual(
            saved["summary"]["overall"],
            {
                "total": 14,
                "correct_facts": 3,
                "correct_abstentions": 1,
                "cross_story_confusions": 5,
                "false_abstentions": 2,
                "other_errors": 3,
                "answerable": {
                    "total": 10,
                    "correct": 3,
                    "cross_story_confusion": 3,
                    "false_abstention": 2,
                    "other_error": 2,
                },
                "unanswerable": {
                    "total": 4,
                    "correct_abstention": 1,
                    "cross_story_confusion": 2,
                    "other_error": 1,
                },
            },
        )
        self.assertEqual(
            saved["summary"]["by_story"]["Cinderella"],
            {
                "total": 7,
                "correct_facts": 1,
                "correct_abstentions": 1,
                "cross_story_confusions": 3,
                "false_abstentions": 1,
                "other_errors": 1,
                "answerable": {
                    "total": 5,
                    "correct": 1,
                    "cross_story_confusion": 2,
                    "false_abstention": 1,
                    "other_error": 1,
                },
                "unanswerable": {
                    "total": 2,
                    "correct_abstention": 1,
                    "cross_story_confusion": 1,
                    "other_error": 0,
                },
            },
        )
        self.assertEqual(
            saved["summary"]["by_story"]["Rotkäppchen"],
            {
                "total": 7,
                "correct_facts": 2,
                "correct_abstentions": 0,
                "cross_story_confusions": 2,
                "false_abstentions": 1,
                "other_errors": 2,
                "answerable": {
                    "total": 5,
                    "correct": 2,
                    "cross_story_confusion": 1,
                    "false_abstention": 1,
                    "other_error": 1,
                },
                "unanswerable": {
                    "total": 2,
                    "correct_abstention": 0,
                    "cross_story_confusion": 1,
                    "other_error": 1,
                },
            },
        )

    def test_reloaded_chat_matches_all_fairy_tales_evaluation_answers(self):
        with mock.patch.dict(evaluate.ANSWER_SETTINGS, max_new_tokens=6):
            report_data = json.loads(
                run(evaluate, "--checkpoint", str(self.checkpoint), "--task", "specialist", "--split", "test")
            )

        chat = TextGenerator(self.checkpoint, temperature=0.2, max_new_tokens=6, top_k=1)
        self.assertEqual(len(report_data["answers"]), 14)
        for item in report_data["answers"]:
            self.assertEqual(chat.generate(item["question"]), item["answer"])


class TextEvaluationCompatibilityTests(unittest.TestCase):
    def test_train_split_of_an_anchored_text_checkpoint_keeps_uniform_windows(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        checkpoint = train_tiny(Path(temporary.name), task="text", text_anchor_fraction=1.0, text_sequence_length=16)

        with mock.patch.object(evaluate, "load_dataset", wraps=evaluate.load_dataset) as load:
            run(evaluate, "--checkpoint", str(checkpoint), "--split", "train")

        self.assertEqual(load.call_args.args[0].text_anchor_fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
