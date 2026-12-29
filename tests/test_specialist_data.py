"""Tests for the specialist question sets and their character encoding."""

import json
import re
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from data.specialist import UNKNOWN_ANSWER, SpecialistDataset, normalize_question

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "specialist"
CORPUS = ROOT / "data" / "cinderella_expanded.txt"
EXAMPLE = "Wer ließ den Ball ankündigen?"


def rows(split):
    return [json.loads(line) for line in (DATA_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def words(question):
    return set(normalize_question(question).split())


def first_story():
    return CORPUS.read_text(encoding="utf-8").split("Cinderella - Zweite Erzählung")[0]


class QuestionSetTests(unittest.TestCase):
    def test_splits_have_the_fixed_distribution(self):
        for split, per_fact, unknown in (("train", 8, 32), ("val", 1, 4), ("test", 1, 4)):
            with self.subTest(split=split):
                facts = Counter(row["fact"] for row in rows(split) if not row["fact"].startswith("unknown"))
                self.assertEqual(len(facts), 10)
                self.assertEqual(set(facts.values()), {per_fact})
                self.assertEqual(len(rows(split)), 10 * per_fact + unknown)
        kinds = Counter(row["fact"] for row in rows("test") if row["fact"].startswith("unknown"))
        self.assertEqual(kinds, {"unknown_offtopic": 2, "unknown_detail": 2})

    def test_each_fact_has_one_answer_and_unknown_rows_abstain(self):
        answers = {}
        for split in ("train", "val", "test"):
            for row in rows(split):
                if row["fact"].startswith("unknown"):
                    self.assertEqual((row["answer"], row["source"]), (UNKNOWN_ANSWER, ""))
                else:
                    answers.setdefault(row["fact"], set()).add(row["answer"])
        self.assertEqual({len(found) for found in answers.values()}, {1})

    def test_no_normalized_question_appears_twice(self):
        questions = [normalize_question(row["question"]) for split in ("train", "val", "test") for row in rows(split)]
        self.assertEqual(len(questions), len(set(questions)))

    def test_every_quote_is_verbatim_in_the_first_story(self):
        story = first_story()
        for split in ("train", "val", "test"):
            for row in rows(split):
                if not row["fact"].startswith("unknown"):
                    self.assertTrue(row["source"])
                    self.assertIn(row["source"], story)

    def test_validation_and_test_characters_are_in_the_inventory(self):
        inventory = set(CORPUS.read_text(encoding="utf-8"))
        inventory.update(char for row in rows("train") for char in row["question"] + row["answer"])
        for split in ("val", "test"):
            for row in rows(split):
                self.assertLessEqual(set(row["question"] + row["answer"]), inventory, row["question"])

    def test_test_questions_are_worded_differently(self):
        others = rows("train") + rows("val")
        for row in rows("test"):
            for other in others:
                ours, theirs = words(row["question"]), words(other["question"])
                overlap = len(ours & theirs) / len(ours | theirs)
                self.assertLessEqual(overlap, 0.6, f"{row['question']} / {other['question']}")
            ours, example = words(row["question"]), words(EXAMPLE)
            self.assertLessEqual(len(ours & example) / len(ours | example), 0.5, row["question"])


class EncodingTests(unittest.TestCase):
    def copy_data(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        target = Path(temporary.name) / "specialist"
        shutil.copytree(DATA_DIR, target)
        return target

    def test_targets_are_shifted_and_the_mask_covers_answer_and_end(self):
        dataset = SpecialistDataset.load(DATA_DIR, CORPUS, ("train", "val"))
        batch = dataset.full_batch("val")

        self.assertTrue(batch["targets_are_aligned"])
        self.assertEqual(batch["inputs"].shape[0], 14)
        self.assertEqual(dataset.vocab_size, len(dataset.tokenizer.vocab) + 2)
        for index, pair in enumerate(dataset.splits["val"]):
            inputs, targets = batch["inputs"][index].tolist(), batch["targets"][index]
            mask = batch["target_mask"][index]
            prompt = dataset.encode_question(pair["question"])
            self.assertEqual(prompt[-1], dataset.separator_id)
            self.assertEqual(inputs[: len(prompt)], prompt)
            self.assertEqual(inputs[1:], targets.tolist()[:-1])
            self.assertEqual(targets[mask].tolist(), dataset.tokenizer.encode(pair["answer"]) + [dataset.end_id])
            self.assertEqual(int(mask.nonzero()[0]), len(prompt) - 1)

    def test_training_batches_are_reproducible_and_cover_every_pair(self):
        dataset = SpecialistDataset.load(DATA_DIR, CORPUS, ("train",))
        seen = set()
        for step in range(7):
            batch = dataset.sample_batch("train", 16, step=step)
            self.assertEqual(batch["inputs"].shape[0], 16)
            seen.update(
                tuple(row[: row.index(dataset.separator_id)]) for row in batch["inputs"].tolist()
            )
        self.assertEqual(len(seen), 112)
        self.assertEqual(
            dataset.sample_batch("train", 16, step=3)["inputs"].tolist(),
            dataset.sample_batch("train", 16, step=3)["inputs"].tolist(),
        )

    def test_only_the_requested_files_are_opened(self):
        data_dir = self.copy_data()
        (data_dir / "test.jsonl").unlink()

        dataset = SpecialistDataset.load(data_dir, CORPUS, ("train", "val"))

        self.assertEqual(set(dataset.splits), {"train", "val"})

    def test_missing_files_abort(self):
        data_dir = self.copy_data()
        (data_dir / "val.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            SpecialistDataset.load(data_dir, CORPUS, ("train", "val"))
        with self.assertRaises(FileNotFoundError):
            SpecialistDataset.load(data_dir, data_dir / "no_corpus.txt", ("train",))

    def test_broken_rows_abort(self):
        good = rows("val")[0]
        cases = {
            "no json": "{",
            "empty file": "",
            "missing key": json.dumps({"question": "Wer?", "answer": "x"}),
            "empty question": json.dumps({**good, "question": " "}),
            "invented quote": json.dumps({**good, "source": "Die Fee kaufte ein Auto."}),
            "unknown character": json.dumps({**good, "question": "Wer § ?"}),
        }
        for name, line in cases.items():
            with self.subTest(name):
                data_dir = self.copy_data()
                (data_dir / "val.jsonl").write_text(line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, re.escape("val.jsonl")):
                    SpecialistDataset.load(data_dir, CORPUS, ("train", "val"))


if __name__ == "__main__":
    unittest.main()
