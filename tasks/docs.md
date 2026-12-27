# Documentation

## Updated

- `README.md`, commit `f414890`: "Lokaler Chat" now covers the ship blocker fix. All three loaders use `weights_only=True`, a checkpoint that tries to run code is refused with `UnpicklingError`, PyTorch 2.6.0 or newer is required (CVE-2025-32434), and the chat still reads the `text_path` named in a checkpoint, so only trusted checkpoints should be used.
- From the first documentation pass, commit `9194923`, still valid:
  - `README.md`: training before the chat, "Cinderella-Profil" (settings, results of R0 to R3, open approaches, training pitfalls), "Zentrenwerte je Sequenz", bridges note, project structure. The durable parts of `tasks/runs.md` and `tasks/plan.md` are there.
  - `SPEC.md`: approved and implemented, goal not reached. It needed no change after the fix round.

No changelog exists, so none was updated.

## Checked

In a temporary export of HEAD before this docs commit, with PyTorch 2.16.0:

- 28 of 28 tests pass.
- The Cinderella training command, shortened to 1 epoch with 2 steps, writes the chat's default checkpoint, and the chat's `TextGenerator` loads it and generates text.
- `chat_app.py` refuses a tampered checkpoint with `UnpicklingError`; the code in it did not run.
- All `torch.load` calls in the repository use `weights_only=True`.

Not repeated: the full training runs (results come from `tasks/runs.md`), and the lower bound PyTorch 2.6.0 itself.

## Removed

Nothing. The only Markdown file on the base branch is `README.md`; it has no `tasks/`, `spec/`, `docs/` or `SPEC*.md` files from earlier runs. No file is marked skip-worktree.

## Can't tell

- `data/cinderella.txt`: no code, config or project doc names it, the profile uses `data/cinderella_expanded.txt`. Kept, because it may be the source of the expanded text.

## ADR outcome

Not needed (`tasks/adr.md`). No ADR was written, so there was no status to set.

## Still open

- The goal of issue #3, a readable sentence, is not reached. Merging should not close the issue automatically. Changing the checkpoint selection or enlarging the corpus needs a human decision.
- The security audit's non-blocking findings are not fixed, among them slow paragraph detection on a corpus with very long runs of blank lines and missing request limits in the local chat (`tasks/ship/security-auditor.md`).
