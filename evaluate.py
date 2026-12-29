from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

import torch

from chat_app import TextGenerator
from config import ExperimentConfig, save_json, set_seed
from data.specialist import normalize_question
from train import experiment_name, load_dataset, make_model, sequence_metrics, train_or_eval_epoch


# The fixed generation settings of the specialist success criteria.
ANSWER_SETTINGS = {"top_k": 1, "temperature": 0.2, "max_new_tokens": 128}


def _contains_marker(normalized_text: str, markers: Iterable[str]) -> bool:
    for marker in markers:
        normalized_marker = normalize_question(marker)
        if normalized_marker and re.search(rf"(?<!\w){re.escape(normalized_marker)}(?!\w)", normalized_text):
            return True
    return False


def judge_answer(pair: dict[str, str], answer: str, rubric: dict[str, Any]) -> str:
    """Classify one generated answer using the pre-training rubric.

    Unambiguous facts from the other story always take precedence, even in mixed
    answers. Abstentions count as a hit only on unanswerable counter-questions.
    """
    normalized = normalize_question(answer)
    story = pair["story"]
    fact = pair["fact"]
    is_unanswerable = fact.startswith("unknown")

    foreign_markers: list[str] = []
    for other_story, markers in rubric["story_markers"].items():
        if other_story != story:
            foreign_markers.extend(markers)
    if not is_unanswerable:
        foreign_markers.extend(rubric["stories"][story][fact]["foreign"])

    if _contains_marker(normalized, foreign_markers):
        return "cross_story_confusion"

    is_abstention = _contains_marker(normalized, rubric["abstention_markers"])
    if is_unanswerable:
        return "correct_abstention" if is_abstention else "other_error"
    if is_abstention:
        return "false_abstention"
    if _contains_marker(normalized, rubric["stories"][story][fact]["expected"]):
        return "correct"
    return "other_error"


def _summarize_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [item for item in items if item["question_type"] == "answerable"]
    unanswerable = [item for item in items if item["question_type"] == "unanswerable"]
    return {
        "total": len(items),
        "correct_facts": sum(item["verdict"] == "correct" for item in answerable),
        "correct_abstentions": sum(item["verdict"] == "correct_abstention" for item in unanswerable),
        "cross_story_confusions": sum(item["verdict"] == "cross_story_confusion" for item in items),
        "false_abstentions": sum(item["verdict"] == "false_abstention" for item in answerable),
        "other_errors": sum(item["verdict"] == "other_error" for item in items),
        "answerable": {
            "total": len(answerable),
            "correct": sum(item["verdict"] == "correct" for item in answerable),
            "cross_story_confusion": sum(item["verdict"] == "cross_story_confusion" for item in answerable),
            "false_abstention": sum(item["verdict"] == "false_abstention" for item in answerable),
            "other_error": sum(item["verdict"] == "other_error" for item in answerable),
        },
        "unanswerable": {
            "total": len(unanswerable),
            "correct_abstention": sum(item["verdict"] == "correct_abstention" for item in unanswerable),
            "cross_story_confusion": sum(item["verdict"] == "cross_story_confusion" for item in unanswerable),
            "other_error": sum(item["verdict"] == "other_error" for item in unanswerable),
        },
    }


def summarize_verdicts(answers: list[dict[str, Any]], story_names: Iterable[str]) -> dict[str, Any]:
    return {
        "overall": _summarize_bucket(answers),
        "by_story": {
            story: _summarize_bucket([item for item in answers if item["story"] == story])
            for story in story_names
        },
    }


def evaluate_answers(checkpoint: str, model: torch.nn.Module, dataset, split: str) -> dict:
    """Loss over all pairs of the split and one answer per question from the chat's generator."""
    batch = dataset.full_batch(split)
    with torch.no_grad():
        metrics = sequence_metrics(
            model(batch["inputs"]), batch["targets"], batch["target_mask"], batch["targets_are_aligned"]
        )
    generator = TextGenerator(Path(checkpoint), **ANSWER_SETTINGS)
    if getattr(dataset, "story_names", ()):
        rubric_path = Path(generator.config.specialist_data_dir) / "rubric.json"
        rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
        answers = []
        for pair in dataset.splits[split]:
            output = generator.generate(pair["question"])
            answers.append(
                {
                    "story": pair["story"],
                    "fact": pair["fact"],
                    "question_type": "unanswerable" if pair["fact"].startswith("unknown") else "answerable",
                    "question": pair["question"],
                    "reference": pair["answer"],
                    "source": pair["source"],
                    "answer": output,
                    "verdict": judge_answer(pair, output, rubric),
                }
            )
        return {
            "loss": metrics["loss"].item(),
            "accuracy": metrics["accuracy"],
            "settings": ANSWER_SETTINGS,
            "summary": summarize_verdicts(answers, dataset.story_names),
            "answers": answers,
        }
    answers = [
        {
            "question": pair["question"],
            "reference": pair["answer"],
            "source": pair["source"],
            "answer": generator.generate(pair["question"]),
        }
        for pair in dataset.splits[split]
    ]
    return {"loss": metrics["loss"].item(), "accuracy": metrics["accuracy"], "settings": ANSWER_SETTINGS, "answers": answers}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ExperimentConfig(**payload["config"])
    if args.task is not None and args.task != config.task:
        raise ValueError(f"Checkpoint task is '{config.task}', cannot evaluate as '{args.task}'")
    if args.task is not None:
        config.task = args.task
    set_seed(config.seed)
    # Paragraph anchoring is a training aid; every evaluated split draws uniform windows.
    config.text_anchor_fraction = 0.0
    text_dataset = load_dataset(config, ("train", args.split))
    model = make_model(config)
    model.load_state_dict(payload["model_state"])
    model.eval()
    if config.task == "specialist":
        metrics = evaluate_answers(args.checkpoint, model, text_dataset, args.split)
    else:
        metrics = train_or_eval_epoch(config, model, None, args.split, text_dataset)
    output_path = Path(config.output_root) / "metrics" / f"{experiment_name(config)}_{args.split}_evaluation.json"
    save_json(output_path, metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
