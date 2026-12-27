# Documentation

## Updated (commit 9194923)

- `README.md`
  - "Lokaler Chat": no longer claims a bundled checkpoint; shows the training command before the chat and states that no readable sentence is produced yet.
  - New "Cinderella-Profil": budget, `learning_rate`, `text_anchor_fraction`, `normalize_local_force`, results of runs R0 to R3 with the unchanged R3 output, open approaches, training pitfalls (silent fallback corpus, overwritten metrics, thread count). Moved from `tasks/runs.md` and `tasks/plan.md`.
  - New "Zentrenwerte je Sequenz": per-sequence `center_values` and checkpoint compatibility.
  - Bridges section: the command inherits the new profile; the results do not cover that variant.
  - Project structure: added `chat_app.py` and `report.py`.
- `SPEC.md`: status now says approved and implemented, goal not reached (criterion 2 unmet, evidence for criterion 3 missing); open questions updated. The criteria are unchanged.

No changelog exists, so none was updated.

## Checked

In a temporary export of the code before the docs commit: the Cinderella training command, shortened to 1 epoch with 2 steps, writes the chat's default checkpoint; `chat_app.py` loads it and answers `/api/generate` with HTTP 200; the bridges command runs, equally shortened; 27 of 27 tests pass. Full training was not repeated; the results come from `tasks/runs.md`.

## Removed

Nothing. The base branch has no `tasks/`, `spec/`, `docs/` or `SPEC*.md` files from earlier runs, and no file is marked skip-worktree.

## Can't tell

- `data/cinderella.txt`: no code, config or doc names it since the profile uses `data/cinderella_expanded.txt`. Kept, because it may be the source of the expanded text.

## ADR outcome

Not needed (`tasks/adr.md`). No ADR was written, so there was no status to set.

## Still open

The goal of issue #3, a readable sentence, is not reached. Merging should not close the issue automatically. Changing the checkpoint selection or enlarging the corpus needs a human decision.
