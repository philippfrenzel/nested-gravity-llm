from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chat_app import TextGenerator
from config import ExperimentConfig, save_json, set_seed
from train import experiment_name, load_dataset, make_model, sequence_metrics, train_or_eval_epoch


# The fixed generation settings of the specialist success criteria.
ANSWER_SETTINGS = {"top_k": 1, "temperature": 0.2, "max_new_tokens": 128}


def evaluate_answers(checkpoint: str, model: torch.nn.Module, dataset, split: str) -> dict:
    """Loss over all pairs of the split and one answer per question from the chat's generator."""
    batch = dataset.full_batch(split)
    with torch.no_grad():
        metrics = sequence_metrics(
            model(batch["inputs"]), batch["targets"], batch["target_mask"], batch["targets_are_aligned"]
        )
    generator = TextGenerator(Path(checkpoint), **ANSWER_SETTINGS)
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
