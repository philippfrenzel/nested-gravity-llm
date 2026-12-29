# Documentation

## Updated

All in commit `c4d8d93`:

- `README.md`
  - "Fachfragen im Chat (Spezialist)": links to both ADRs, the format of the question files, what makes loading fail, the need for `text_path`, when a data change makes the chat refuse a checkpoint, and where `evaluate.py` saves the answers.
  - Limits of the result: 9 of the 10 answerable test questions also got "Das weiß ich nicht.", so the abstentions do not show that the model recognises missing knowledge. The 14 test questions are now known, so a new attempt needs new ones.
  - The warning about untrusted checkpoints now names `specialist_data_dir` (review nit 2).
  - The silent fallback text is now described as specific to `task: text`. The `specialist` task, the extra fields in the training JSON and `docs/decisions/` are listed.
- `SPEC-specialist.md`: status changed from "Zur Freigabe" to approved and implemented, quality goal missed (criteria 2 and 3). Open questions updated.
- ADR 0001 and 0002: status and one factual correction each, see "ADR outcome".

No changelog exists, so none was updated.

## Checked

With Python 3.12 and PyTorch 2.16.0 (CPU):

- 58 of 58 tests pass (run before the documentation edits; no code or test changed since).
- In a temporary export of HEAD, a shortened training with `configs/specialist.yaml` (1 epoch, 2 steps), `evaluate.py --split val` and `visualize.py` ran.
- `train.py --task specialist` works with `--text-path`. Without it, it stops with a `TypeError`; with a missing file, with a `FileNotFoundError`.
- The chat loader refuses a checkpoint when a training pair adds a new character. It still loads one after a training pair is removed without changing the inventory.

Not repeated: the full training runs and the test with S3. Those figures come from `tasks/runs.md`.

## Removed

Nothing, so there is no removal commit.

- `SPEC.md` describes issue #3, which is closed. It stays because this run's `SPEC-specialist.md` builds on its rules and links to it. If both specs are retired later, move the shared rules first.
- `tasks/fix-rounds.md`, `tasks/ship/security-auditor.md` and `tasks/ship/test-engineer.md` come from the earlier run. Fabro hides them from this run (skip-worktree), so they were left alone.
- `tasks/runs.md` was extended by this run, and the README refers to it for all answers and losses.

## Can't tell

- `data/cinderella.txt`: no code, configuration or project documentation names it. Kept, because it may be the source of the expanded text.

## ADR outcome

Accepted at the gate. Both are now `Accepted`; neither supersedes an older ADR.

- `docs/decisions/0001-train-character-level-nested-gravity-from-scratch-for-specialist-qa.md`. Corrected after acceptance: the final training loss was 0.0001 to 0.0002, not 0.0001 in every run.
- `docs/decisions/0002-encode-specialist-qa-with-out-of-inventory-tokens-and-shared-inference.md`. Corrected after acceptance: a data change invalidates a checkpoint only if it changes the character inventory. The old sentence contradicted the ADR's own last point.

The decisions themselves are unchanged.

## Still open

- The quality goal of issue #5 is missed: 0 of 10 facts and 3 of 4 abstentions. A human should decide whether merging may close the issue.
- No human has checked the 14 individual test judgements yet.
- `train.py --config configs/default.yaml --task associative_recall` fails with an `IndexError`, on `main` too (`tasks/verify.md`). Not documented in the README, because it is a defect to fix.
- The review's optional code findings are not fixed, among them the unclear `TypeError` when `text_path` is missing (`tasks/review.md`).
