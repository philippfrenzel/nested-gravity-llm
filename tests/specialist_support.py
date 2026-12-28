"""Shared helper: train a tiny specialist checkpoint into a temporary directory."""

import contextlib
import io
import sys
from pathlib import Path
from unittest import mock

import train

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "specialist"
CORPUS = ROOT / "data" / "cinderella_expanded.txt"


def train_tiny(directory: Path, data_dir: Path = DATA_DIR, **overrides) -> Path:
    """Run train.main with a minimal specialist profile and return the checkpoint path."""
    settings = {
        "task": "specialist",
        "embedding_dim": 16,
        "hidden_dim": 16,
        "gravity_dim": 4,
        "num_centers": 2,
        "local_window": 4,
        "epochs": 1,
        "batch_size": 4,
        "steps_per_epoch": 2,
        "val_steps": 1,
        "text_path": repr(str(CORPUS)),
        "specialist_data_dir": repr(str(data_dir)),
        "output_root": repr(str(directory)),
        **overrides,
    }
    config_path = directory / "tiny.yaml"
    config_path.write_text("\n".join(f"{key}: {value}" for key, value in settings.items()), encoding="utf-8")
    checkpoint = directory / "tiny.pt"
    argv = ["train.py", "--config", str(config_path), "--checkpoint-path", str(checkpoint)]
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        train.main()
    return checkpoint
