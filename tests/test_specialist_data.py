"""Tests for the specialist question sets and their character encoding."""

import json
import re
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from data.specialist import UNKNOWN_ANSWER, SpecialistDataset, normalize_question, parse_story_sections

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "specialist"
CORPUS = ROOT / "data" / "cinderella_expanded.txt"
FAIRY_TALES_DIR = ROOT / "data" / "fairy_tales"
FAIRY_TALES_CORPUS = FAIRY_TALES_DIR / "corpus.txt"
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


class MultiStoryBindingTests(unittest.TestCase):
    SHORT_CORPUS = (
        "Cinderella - Erste Erzählung\n\n"
        "Cinderella verlor auf der Treppe einen Schuh.\n\n"
        "Rotkäppchen - Nacherzählung\n\n"
        "Rotkäppchen begegnete im Wald einem Wolf.\n"
    )

    def make_dataset_dir(self, train_rows, val_rows=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        corpus = root / "corpus.txt"
        corpus.write_text(self.SHORT_CORPUS, encoding="utf-8")
        data_dir = root / "pairs"
        data_dir.mkdir()
        (data_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
            encoding="utf-8",
        )
        if val_rows is not None:
            (data_dir / "val.jsonl").write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in val_rows) + "\n",
                encoding="utf-8",
            )
        return data_dir, corpus

    def valid_rows(self):
        return [
            {
                "story": "Cinderella",
                "question": "Was verlor das Mädchen im Märchen Cinderella?",
                "answer": "Einen Schuh.",
                "fact": "shoe",
                "source": "Cinderella verlor auf der Treppe einen Schuh.",
            },
            {
                "story": "Rotkäppchen",
                "question": "Welchem Tier begegnet das Mädchen im Märchen Rotkäppchen?",
                "answer": "Einem Wolf.",
                "fact": "opponent",
                "source": "Rotkäppchen begegnete im Wald einem Wolf.",
            },
            {
                "story": "Rotkäppchen",
                "question": "Was verlor das Mädchen im Märchen Rotkäppchen auf der Treppe?",
                "answer": UNKNOWN_ANSWER,
                "fact": "unknown_cross",
                "source": "",
            },
        ]

    def test_valid_quotes_and_abstentions_load_for_both_stories(self):
        data_dir, corpus = self.make_dataset_dir(self.valid_rows())

        dataset = SpecialistDataset.load(data_dir, corpus, ("train",))

        self.assertEqual(dataset.story_names, ("Cinderella", "Rotkäppchen"))
        self.assertEqual(
            dataset.story_headings,
            {
                "Cinderella": "Cinderella - Erste Erzählung",
                "Rotkäppchen": "Rotkäppchen - Nacherzählung",
            },
        )
        self.assertEqual(len(dataset.splits["train"]), 3)

    def test_swapped_quotes_are_rejected_in_both_directions(self):
        cinderella_row, rotkaeppchen_row, _ = self.valid_rows()
        cases = {
            "cinderella using rotkaeppchen quote": {**cinderella_row, "source": rotkaeppchen_row["source"]},
            "rotkaeppchen using cinderella quote": {**rotkaeppchen_row, "source": cinderella_row["source"]},
        }
        for name, bad_row in cases.items():
            with self.subTest(name):
                data_dir, corpus = self.make_dataset_dir(self.valid_rows(), val_rows=[bad_row])
                with self.assertRaisesRegex(ValueError, re.escape("val.jsonl")):
                    SpecialistDataset.load(data_dir, corpus, ("train", "val"))

    def test_missing_wrong_or_ambiguous_story_names_are_rejected(self):
        cinderella_row, rotkaeppchen_row, _ = self.valid_rows()
        without_story = {key: value for key, value in cinderella_row.items() if key != "story"}
        cases = {
            "missing story field": without_story,
            "unknown story value": {**cinderella_row, "story": "Schneewittchen"},
            "missing story name in question": {**cinderella_row, "question": "Was verlor das Mädchen auf der Treppe?"},
            "wrong story name in question": {
                **cinderella_row,
                "question": "Was verlor das Mädchen im Märchen Rotkäppchen?",
            },
            "both story names in question": {
                **rotkaeppchen_row,
                "question": "Welchem Tier begegnet Rotkäppchen statt Cinderella?",
            },
        }
        for name, bad_row in cases.items():
            with self.subTest(name):
                data_dir, corpus = self.make_dataset_dir(self.valid_rows(), val_rows=[bad_row])
                with self.assertRaisesRegex(ValueError, re.escape("val.jsonl")):
                    SpecialistDataset.load(data_dir, corpus, ("train", "val"))

    def test_invalid_abstentions_are_rejected(self):
        cinderella_row, _, unknown_row = self.valid_rows()
        cases = {
            "unknown with source": {**unknown_row, "source": cinderella_row["source"]},
            "unknown with wrong answer": {**unknown_row, "answer": "Einen Schuh."},
            "unknown missing story name in question": {
                **unknown_row,
                "question": "Was verlor das Mädchen auf der Treppe?",
            },
        }
        for name, bad_row in cases.items():
            with self.subTest(name):
                data_dir, corpus = self.make_dataset_dir(self.valid_rows(), val_rows=[bad_row])
                with self.assertRaisesRegex(ValueError, re.escape("val.jsonl")):
                    SpecialistDataset.load(data_dir, corpus, ("train", "val"))

    def test_fairy_tales_corpus_keeps_first_cinderella_verbatim_and_adds_rotkaeppchen(self):
        sections, headings = parse_story_sections(FAIRY_TALES_CORPUS.read_text(encoding="utf-8"))

        self.assertEqual(tuple(sections), ("Cinderella", "Rotkäppchen"))
        self.assertEqual(headings["Cinderella"], "Cinderella - Erste Erzählung")
        self.assertEqual(sections["Cinderella"].strip(), first_story().strip())
        self.assertIn("Rotkäppchen", sections["Rotkäppchen"])
        self.assertIn("Wolf", sections["Rotkäppchen"])
        self.assertIn("Jäger", sections["Rotkäppchen"])


def fairy_rows(split):
    return [json.loads(line) for line in (FAIRY_TALES_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


class FairyTalesQuestionSetTests(unittest.TestCase):
    STORIES = ("Cinderella", "Rotkäppchen")
    COMPARABLE_FACTS = ("helper", "opponent", "place", "warning")

    def test_splits_have_the_symmetric_two_story_distribution(self):
        for split, per_fact, unknown in (("train", 8, 16), ("val", 1, 2), ("test", 1, 2)):
            with self.subTest(split=split):
                all_rows = fairy_rows(split)
                self.assertEqual(len(all_rows), 2 * (5 * per_fact + unknown))
                for story in self.STORIES:
                    story_rows = [row for row in all_rows if row["story"] == story]
                    facts = Counter(row["fact"] for row in story_rows if not row["fact"].startswith("unknown"))
                    unknowns = [row for row in story_rows if row["fact"].startswith("unknown")]
                    self.assertEqual(len(facts), 5, f"{split}:{story}")
                    self.assertEqual(set(facts.values()), {per_fact}, f"{split}:{story}")
                    self.assertEqual(len(unknowns), unknown, f"{split}:{story}")
                    self.assertEqual({row["fact"] for row in unknowns}, {"unknown_cross"})

    def test_comparable_facts_have_distinct_references_and_all_answers_are_story_disjoint(self):
        by_story_fact = {}
        for split in ("train", "val", "test"):
            for row in fairy_rows(split):
                if row["fact"].startswith("unknown"):
                    self.assertEqual((row["answer"], row["source"]), (UNKNOWN_ANSWER, ""))
                else:
                    by_story_fact.setdefault((row["story"], row["fact"]), set()).add(row["answer"])
        self.assertEqual({len(found) for found in by_story_fact.values()}, {1})

        answers_by_story = {story: {} for story in self.STORIES}
        for (story, fact), answers in by_story_fact.items():
            answers_by_story[story][fact] = next(iter(answers))

        for fact in self.COMPARABLE_FACTS:
            self.assertIn(fact, answers_by_story["Cinderella"])
            self.assertIn(fact, answers_by_story["Rotkäppchen"])
            self.assertNotEqual(answers_by_story["Cinderella"][fact], answers_by_story["Rotkäppchen"][fact])

        self.assertTrue(set(answers_by_story["Cinderella"].values()).isdisjoint(answers_by_story["Rotkäppchen"].values()))

    def test_no_normalized_question_overlaps_within_or_across_splits(self):
        questions = [
            normalize_question(row["question"])
            for split in ("train", "val", "test")
            for row in fairy_rows(split)
        ]
        self.assertEqual(len(questions), len(set(questions)))

    def test_all_splits_load_through_dataset_and_stay_within_inventory_and_chat_limit(self):
        dataset = SpecialistDataset.load(FAIRY_TALES_DIR, FAIRY_TALES_CORPUS, ("train", "val", "test"))

        self.assertEqual(dataset.story_names, self.STORIES)
        for split in ("train", "val", "test"):
            for row in dataset.splits[split]:
                self.assertLessEqual(len(row["question"]), 128, row["question"])
                self.assertLessEqual(len(row["question"]) + len(row["answer"]) + 2, 256, row["question"])

    def test_rubric_covers_all_facts_and_separates_story_markers(self):
        rubric = json.loads((FAIRY_TALES_DIR / "rubric.json").read_text(encoding="utf-8"))
        sections, _ = parse_story_sections(FAIRY_TALES_CORPUS.read_text(encoding="utf-8"))
        normalized_sections = {story: normalize_question(text) for story, text in sections.items()}

        self.assertTrue(rubric["abstention_markers"])
        for story in self.STORIES:
            other = "Rotkäppchen" if story == "Cinderella" else "Cinderella"
            markers = rubric["story_markers"][story]
            self.assertTrue(markers)
            for marker in markers:
                norm_marker = normalize_question(marker)
                self.assertIsNone(
                    re.search(rf"(?<!\w){re.escape(norm_marker)}(?!\w)", normalized_sections[other]),
                    f"marker {marker!r} for {story} also appears in {other}",
                )

        # Every answerable fact matches the rubric reference and has expected + foreign markers.
        for row in fairy_rows("test"):
            if row["fact"].startswith("unknown"):
                continue
            entry = rubric["stories"][row["story"]][row["fact"]]
            self.assertEqual(entry["reference"], row["answer"])
            self.assertTrue(entry["expected"])
            self.assertTrue(entry["foreign"])

    def test_every_counter_question_is_absent_from_target_story_and_present_in_other_story(self):
        rubric = json.loads((FAIRY_TALES_DIR / "rubric.json").read_text(encoding="utf-8"))
        sections, _ = parse_story_sections(FAIRY_TALES_CORPUS.read_text(encoding="utf-8"))
        normalized_sections = {story: normalize_question(text) for story, text in sections.items()}

        for split in ("train", "val", "test"):
            for row in fairy_rows(split):
                if not row["fact"].startswith("unknown"):
                    continue
                target = row["story"]
                other = "Rotkäppchen" if target == "Cinderella" else "Cinderella"
                question = normalize_question(row["question"])
                other_markers = [
                    normalize_question(marker)
                    for marker in rubric["story_markers"][other]
                    if normalize_question(marker) != normalize_question(other)
                ]
                matched = [
                    marker
                    for marker in other_markers
                    if re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", question)
                ]
                self.assertTrue(matched, f"{split}: counter-question has no concept from {other}: {row['question']}")
                for marker in matched:
                    self.assertIsNotNone(
                        re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", normalized_sections[other]),
                        f"marker {marker!r} missing from {other} corpus for {row['question']}",
                    )
                    self.assertIsNone(
                        re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", normalized_sections[target]),
                        f"marker {marker!r} unexpectedly present in {target} corpus for {row['question']}",
                    )


if __name__ == "__main__":
    unittest.main()
