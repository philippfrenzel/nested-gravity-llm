Verdict: Approve
Commit: 5029d1e4e8c67569c658d8ff7b6fd5997851b40c

# Five-Axis Code Review (Round 3) — Issue #3 (Cinderella sentence)

Reviewed ref: `5029d1e4e8c67569c658d8ff7b6fd5997851b40c` (clean working tree verified before running checks).
Incremental scope: commits added since Round 2 (`22073f9f7406882323d5225bdc6b97b52d4ec6ca..HEAD`, specifically `9194923`, `f4fcfe9`, `cc41917`, `8fd72c2`).
Base `REVIEW.md`: none on `main`.
Triage route/focus (`tasks/triage.md`): `Route: feature`, `Risk: none`, `Review focus: correctness, performance`, `Build skills: incremental-implementation, test-driven-development, source-driven-development, doubt-driven-development`.
Verification run: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1 python3 -m unittest discover -s tests -v` — 28/28 tests pass in 3.83s; zero tests deleted, skipped, or loosened (one security regression test added).

## Resolution of Previous Findings & Ship Blocker

- **Round 2 (`tasks/review.md`):** Had zero Critical and zero Required findings (`Verdict: Approve`).
- **Ship blocker (`chat_app.py` unsafe deserialization, fixed after `ship_gate` -> `[F] Fix blockers first`):**
  - `chat_app.py:94` (`f4fcfe9`): Switched `torch.load(checkpoint_path, map_location="cpu", weights_only=True)`, matching `evaluate.py:24` and `visualize.py:43`. Verified compatible with `train.py:293` (checkpoints contain only tensors and plain Python primitives from `ExperimentConfig.to_dict()` and `history`).
  - `tests/test_chat_app.py:20-28, 77-87` (`f4fcfe9`): Added `test_loading_a_tampered_checkpoint_does_not_run_its_code` using a `CodeOnLoad` pickle gadget that attempts `Path.touch(marker)`.
    - **Independent mutation verification (isolated `git archive HEAD` copy):** Reverting `chat_app.py:94` to `weights_only=False` → **killed** (`AssertionError: True is not false : loading the checkpoint executed code from the file`).
  - `tests/test_training.py:284` (`cc41917`): Added `weights_only=True` to the remaining test `torch.load` call; all 5 `torch.load` calls across the repository (`chat_app.py:94`, `evaluate.py:24`, `visualize.py:43`, `tests/test_chat_app.py:81`, `tests/test_training.py:284`) now explicitly pass `weights_only=True`.
  - `requirements.txt:1` (`8fd72c2`): Raised minimum constraint to `torch>=2.6.0` to close CVE-2025-32434 (GHSA-53q9-r3pm-6pq6), compatible with `.devcontainer/devcontainer.json:5` and the tested PyTorch `2.16.0+cpu` environment.

## Five-Axis Summary (Commits `9194923`, `f4fcfe9`, `cc41917`, `8fd72c2`)

1. **Correctness (Review focus):**
   - `chat_app.py:94` and `tests/test_training.py:284` load valid checkpoints cleanly under `weights_only=True` while blocking arbitrary pickle execution.
   - `README.md` (`9194923`) accurately matches repository facts: corpus length (`13.351` UTF-8 characters in `data/cinderella_expanded.txt`), `configs/cinderella.yaml` budget/defaults/settings, R0–R3 metrics and verbatim R3 output from `tasks/runs.md`, default chat checkpoint path (`outputs/checkpoints/nested_gravity_text_char_best.pt`), and CLI flag availability in `train.py:20-35`. `SPEC.md:5,75` accurately reflects the approved status and unmet Criterion 2/3.
2. **Readability:** Clear, minimal diffs; `CodeOnLoad` in `tests/test_chat_app.py:20-28` has a concise docstring explaining its role; documentation updates in `README.md` are well-structured and transparent about limitations.
3. **Architecture:** Consistent `weights_only=True` usage across all checkpoint loaders; no unnecessary abstractions or cross-layer leakage.
4. **Security:** Closes the High-severity CWE-502 deserialization vulnerability in `chat_app.py:94`, hardens `tests/test_training.py:284`, and pins `torch>=2.6.0` in `requirements.txt:1` against CVE-2025-32434. No secrets added.
5. **Performance (Review focus):** No performance regressions introduced; `weights_only=True` adds no overhead, and full 28-test suite runs in 3.83s.

## Findings

### Critical

None.

### Required

None.

### Optional

1. **`tests/test_chat_app.py:84-85`:** `with contextlib.suppress(pickle.UnpicklingError):` checks that the tampered checkpoint does not execute code, but would also pass if a future loader silently accepted the tampered file without raising. Consider switching to `with self.assertRaises(pickle.UnpicklingError):` (while keeping `self.assertFalse(marker.exists(), ...)`) to assert that tampered checkpoints are explicitly rejected as well as non-executing.

### Nits

None.

## Acknowledged (accepted at `verify_gate`)

The human selected `[C] Continue - accept the open points, go to review` at `verify_gate`; the following open points from `tasks/verify.md` and `tasks/fix-rounds.md` are recorded as acknowledged rather than Required:

- **Spec Criterion 2 (readable Cinderella sentence):** None of the four planned runs (R0–R3) produced a sentence terminator or a readable sentence under the `val_loss`-selected checkpoint within 20 epochs; re-verification on `06c144b` confirmed bit-identical weights and output, and Checkpoint C requires a human decision before further runs or corpus/selection changes.
- **Spec Criterion 3 & Task 7 (`README.md`):** `README.md` honestly documents the runs and failure, but evidence of a readable sentence requires a passing run.
- **Human sentence confirmation:** Pending a passing run.
- **Non-blocker ship recommendations (`tasks/fix-rounds.md`):** The non-blocker recommendations from the previous ship decision were intentionally deferred (out of scope for the ship-blocker fix round and already outside the incremental diff since Round 2).
