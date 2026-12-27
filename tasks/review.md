Verdict: Approve
Commit: 22073f9f7406882323d5225bdc6b97b52d4ec6ca

# Five-Axis Code Review (Round 2) — Issue #3 (Cinderella sentence)

Reviewed ref: `22073f9f7406882323d5225bdc6b97b52d4ec6ca` (clean working tree verified before running checks).
Incremental scope: commits added since Round 1 (`a5984345ffa04dd4e99984dcb7d53ae649fe96eb..HEAD`, specifically code/test commits `6437164` and `417cb1f`).
Base `REVIEW.md`: none on `main`.
Triage route/focus (`tasks/triage.md`): `Route: feature`, `Risk: none`, `Review focus: correctness, performance`, `Build skills: incremental-implementation, test-driven-development, source-driven-development, doubt-driven-development`.
Verification run: `PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1 python3 -m unittest discover -s tests -v` — 27/27 tests pass in 3.71s; zero tests deleted, skipped, or loosened.

## Resolution of Round 1 Findings

1. **Required #1 (Unvalidated `anchor_fraction` and unhandled empty `paragraph_starts`) — Resolved** (`6437164`)
   - `data/text_data.py:39-42`: `CharacterTextDataset.__post_init__` rejects any value outside `[0.0, 1.0]` (including negative values, values `> 1.0`, `NaN`, and `±inf`) with a descriptive `ValueError`.
   - `data/text_data.py:86-90`: `sample_batch` checks `candidates.size > 0` before calling `generator.choice`, keeping the uniformly sampled `starts` intact when a corpus has no matching paragraph starts and avoiding any scan when `anchored == 0`.
   - `tests/test_training.py:223-240`: Covers out-of-range/non-finite values, boundary values `0.0` and `1.0`, and an indented corpus with zero paragraph starts.

2. **Required #2 (Untested call-site wiring for both new feature flags) — Resolved** (`417cb1f`)
   - `tests/test_shapes.py:87-102`: `test_forward_applies_the_local_force_normalization` compares `forward()` outputs and `mean_local_force_norm` on identical weights (`normalize_local_force=False` vs `True`).
   - `tests/test_training.py:254-292`: `test_training_run_applies_the_profile_flags` runs `train.main()` end-to-end with a tiny temporary config and verifies deterministic baseline weights and distinct trained weights when `text_anchor_fraction: 1.0` or `normalize_local_force: true` is enabled.
   - **Independent mutation verification (isolated `git archive HEAD` copy):**
     - Dropping `anchor_fraction` validation (`data/text_data.py:41`) → **killed**.
     - Reverting `if candidates.size > 0:` to `if anchored:` (`data/text_data.py:88`) → **killed**.
     - Bypassing `_combine_local_force` in `NestedGravitationalLM.forward` (`models/nested_gravity.py:226`) → **killed**.
     - Dropping `config.text_anchor_fraction` from `CharacterTextDataset.from_path` (`train.py:253`) → **killed**.

## Five-Axis Summary (Commits `6437164`, `417cb1f`)

1. **Correctness (Review focus):** Boundary validation and empty-candidate fallback in `data/text_data.py:39-42, 86-90` handle negative, `> 1`, `NaN`, `inf`, boundary `0.0`/`1.0`, and empty-paragraph-start inputs cleanly without altering RNG consumption for unanchored or fallback batches. All four new tests verify behavior end-to-end and kill the targeted mutations.
2. **Readability:** Clear docstrings, concise guard logic, self-contained tests with temporary directories and deterministic seeding.
3. **Architecture:** Validation lives in `CharacterTextDataset.__post_init__` (owning boundary), no unnecessary helpers or abstractions introduced.
4. **Security:** External YAML config input `text_anchor_fraction` is now validated at the dataset boundary; test YAML paths use `!r` quoting (`tests/test_training.py:275-276`); no new dependencies or secrets.
5. **Performance (Review focus):** When `anchored == 0`, `sample_batch` skips `paragraph_starts` completely (`data/text_data.py:87`). No new loops, queries, or heavy allocations introduced; full 27-test suite completes in 3.71s.

## Findings

### Critical

None.

### Required

None.

### Optional

None (no new Optional findings in commits since `a5984345ffa04dd4e99984dcb7d53ae649fe96eb`; Round 1 Optional items were intentionally left untouched in Fix Round 1 and are not repeated here).

### Nits

None.

## Acknowledged (accepted at `verify_gate`)

The human selected `[C] Continue - accept the open points, go to review` at `verify_gate`; the following blocked items from `tasks/verify.md` and `tasks/fix-rounds.md` are recorded as acknowledged rather than Required:

- **Spec Criterion 2 (readable Cinderella sentence):** None of the four planned runs (R0–R3) produced a sentence terminator or a readable sentence under the `val_loss`-selected checkpoint within 20 epochs; re-running training after Fix Round 1 reproduced bit-identical `cinderella_r3.pt` weights and output, and execution stopped at Checkpoint C per `tasks/plan.md`.
- **Spec Criterion 3 & Task 7 (`README.md`):** No passing run exists to document in `README.md`, and its pre-existing "Lokaler Chat" section still mentions an included checkpoint not present in the repository.
- **Human sentence confirmation:** Pending a passing run.
