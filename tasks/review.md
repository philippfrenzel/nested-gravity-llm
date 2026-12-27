Verdict: Fix
Commit: a5984345ffa04dd4e99984dcb7d53ae649fe96eb

# Five-Axis Code Review — Issue #3 (Cinderella sentence)

Reviewed ref: `a5984345ffa04dd4e99984dcb7d53ae649fe96eb` (`git diff main...HEAD`, clean working tree verified before running checks).
Base `REVIEW.md`: none on `main`.
Triage route/focus (`tasks/triage.md`): `Route: feature`, `Risk: none`, `Review focus: correctness, performance`, `Build skills: incremental-implementation, test-driven-development, source-driven-development, doubt-driven-development`.
Verification run: `PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1 python3 -m unittest discover -s tests -v` — 23/23 tests pass in 3.43s; zero tests deleted, skipped, or loosened compared to `main`.

## Five-Axis Summary

1. **Correctness (Review focus):** Per-sequence center tracking (`models/nested_gravity.py:134-149, 183, 250, 274-276, 360`) and local force normalization (`models/nested_gravity.py:116-132`) are mathematically sound and preserve checkpoint `state_dict` compatibility and causality. Two issues require fixing before approval: unvalidated `anchor_fraction` / empty `paragraph_starts` crashes in `data/text_data.py`, and missing call-site test coverage confirmed by mutation testing.
2. **Readability:** Clear docstrings, concise commit history, clean naming, and minimal diffs (~140 lines of production code + ~210 lines of tests).
3. **Architecture:** Clean module boundaries, backward-compatible defaults (`text_anchor_fraction: 0.0`, `normalize_local_force: False`), and preserved `(num_centers, hidden_dim)` buffer contract across `train.py`, `evaluate.py`, `chat_app.py`, `visualize.py`, and baseline models.
4. **Security:** No secrets, no new dependencies (`requirements.txt` unchanged), no injection/XSS/SSRF/auth surfaces touched. External YAML config input `text_anchor_fraction` lacks boundary validation (covered in Required #1).
5. **Performance (Review focus):** Per-sequence `center_values` keeps step time reasonable (measured `0.549 s` unnormalized vs `0.572 s` normalized per fwd+bwd step on 16×128 CPU with `OMP_NUM_THREADS=1`). `paragraph_starts` re-scans `self.text` on every step (`0.34 ms/call` on the 13 KB corpus — negligible here, ~0.4 s across 1,200 steps), and its `\n\s*\n` regex has quadratic backtracking on long blank-line runs (Optional #1).

## Build Skills Adherence

- **incremental-implementation:** Followed — small, single-purpose commits (`ab7e6db`..`afd2367`) with standalone descriptions and incremental runs R0–R3 in `tasks/runs.md`.
- **test-driven-development:** Partially followed — each code change added unit tests and `test_batch_rows_do_not_influence_each_other` reproduces the failure on `main`, but call-site wiring for both new feature flags and boundary/edge cases in `data/text_data.py` were missed (Required #1 and #2).
- **source-driven-development / doubt-driven-development:** Followed — baseline facts were measured before changing code, verbatim outputs and negative verdicts were recorded honestly in `tasks/runs.md`, and Checkpoint C stopped at R3 instead of claiming success.

## Findings

### Critical

None.

### Required

1. **Unvalidated `anchor_fraction` and unhandled empty `paragraph_starts` crash `sample_batch`** — `data/text_data.py:36, 64-68, 80-83` (also configured via `config.py:52`)
   - **Evidence:** `CharacterTextDataset` never validates `anchor_fraction` ∈ `[0.0, 1.0]`, and `sample_batch` passes `self.paragraph_starts(max_start + 1)` straight to `generator.choice(..., size=anchored)` without checking that it is non-empty.
   - Verified empirically:
     - `anchor_fraction = -0.25` → `anchored = -2` (truthy) → `ValueError: negative dimensions are not allowed`.
     - `anchor_fraction = 1.5` with `batch_size = 8` → `anchored = 12` → `ValueError: could not broadcast input array from shape (12,) into shape (8,)`.
     - Any corpus starting with leading whitespace/newline and having no unindented blank-line-separated paragraphs in `[0, max_start]` (for example `"\n  Absatz 1...\n\n  Absatz 2..."`, where `(?=\S)` fails on leading spaces after `\n\s*\n`) yields an empty `paragraph_starts` array → `ValueError: a cannot be empty unless no samples are taken`.
   - **Fix:** Validate `0.0 <= self.anchor_fraction <= 1.0` (raising `ValueError` on invalid or non-finite values) in `CharacterTextDataset.__post_init__`. In `sample_batch`, assign `candidates = self.paragraph_starts(max_start + 1)` and guard `if anchored and candidates.size > 0:` before calling `generator.choice` (leaving the already-sampled uniform `starts` intact when no paragraph starts exist). Add unit tests in `tests/test_training.py` covering out-of-range `anchor_fraction` and a corpus with no matching paragraph starts.

2. **Pattern: Call-site wiring for both new feature flags is untested (mutations survive all 23 tests)** — `models/nested_gravity.py:226` (`tests/test_shapes.py:78-95`, `tests/test_causality.py:36-47`) and `train.py:252-254` (`tests/test_training.py:187-229`)
   - **Evidence (mutation experiments on an isolated `git archive HEAD` copy):**
     1. Replacing `raw_force = self._combine_local_force(gate, kernel, direction, values)` at `models/nested_gravity.py:226` with the old unnormalized sum `((gate * kernel).unsqueeze(-1) * direction * values).sum(dim=1)` leaves all 23 tests passing. `tests/test_shapes.py:78-95` only calls the private helper `_combine_local_force` directly, and `tests/test_causality.py:36-47` only checks causality (which holds regardless of normalization).
     2. Removing `config.text_anchor_fraction` from `CharacterTextDataset.from_path(...)` at `train.py:253` leaves all 23 tests passing, because `tests/test_training.py` tests `CharacterTextDataset` and `build_config` separately without testing the `train.py` wiring.
   - **Fix:**
     - Add a behavioral `forward()` test in `tests/test_shapes.py` that loads the same `state_dict` into two `NestedGravitationalLM` instances (`normalize_local_force=False` vs `True`), runs both on the same multi-token sequence (`len > 2`), and asserts that their output logits differ and `mean_local_force_norm` changes as expected.
     - Add a test in `tests/test_training.py` verifying that `train.main()` (or a small dataset-builder helper used by `train.main()`) passes `config.text_anchor_fraction` to `CharacterTextDataset.from_path`.

### Optional

1. **Re-scanning `self.text` every step and quadratic regex backtracking in `paragraph_starts`** — `data/text_data.py:64-68, 83`
   - `sample_batch` invokes `re.finditer(r"(?:\A|\n\s*\n)(?=\S)", self.text)` over the entire corpus on every training step (measured `0.34 ms/call` on the 13 KB Cinderella corpus, negligible there, but O(steps × corpus_size) on larger corpora). Because `\s` includes `\n`, `\n\s*\n` also backtracks quadratically on runs of blank lines (measured `4.3 s` for 20,000 consecutive newlines).
   - **Suggestion:** Compute paragraph starts once in `__post_init__` with a linear scan (e.g., iterating `self.text.splitlines(keepends=True)` tracking byte/char offsets) and slice/filter by `< length` in `paragraph_starts(length)`.

2. **`interaction_trace` records unnormalized weights when `normalize_local_force=True`** — `models/nested_gravity.py:229`
   - `interaction_trace[t, start : start + prev_hidden.size(1)] = (gate[0] * kernel[0]).detach()` does not divide by `kernel[0].sum().clamp_min(1e-8)` when `self.normalize_local_force` is enabled, so `visualize.py`'s `gravitational_interaction_strength.png` no longer reflects the effective local weights.
   - **Suggestion:** Normalize the recorded trace weights by `kernel[0].sum().clamp_min(1e-8)` when `self.normalize_local_force` is `True`.

3. **Extra `(batch, centers, hidden)` division every timestep in `_update_centers`** — `models/nested_gravity.py:146-149`
   - `mass * hidden_state.unsqueeze(1) / mass.clamp_min(1e-6)` performs elementwise division across the full `(batch, centers, hidden)` tensor 128 times per forward pass, even though `mass / mass.clamp_min(1e-6)` is `(batch, centers, 1)` (and equals `1.0` everywhere `mass >= 1e-6`).
   - **Suggestion:** Compute `scale = mass / mass.clamp_min(1e-6)` on `(batch, centers, 1)` before multiplying by `hidden_state.unsqueeze(1)` (or drop the `scale` factor if `<5e-8` sub-threshold parity is not needed).

4. **R2 and R3 settings in `configs/cinderella.yaml` did not beat R1** — `configs/cinderella.yaml:45, 48` (`tasks/runs.md:161-173`)
   - In `tasks/runs.md`, R2 (`text_anchor_fraction: 0.25`, val loss `1.6487`) and R3 (`normalize_local_force: true`, val loss `1.6395`) both had slightly worse validation loss than R1 (`1.6342`) and reintroduced repetition loops in the generated continuation.
   - **Suggestion:** If a follow-up run changes checkpoint selection or corpus size, consider re-testing from the R1 config before keeping both flags enabled by default in `configs/cinderella.yaml`.

### Nits

1. `tests/test_chat_app.py:38-39`: Use `repr(str(CORPUS))` / `repr(str(root))` (or `.as_posix()`) instead of `f"'{CORPUS}'"` so `ast.literal_eval` in `config.py:74` cannot misinterpret backslashes on Windows paths.
2. `tests/test_shapes.py:64`: Prefer a dict literal `{...}` over `dict(...)` to match the rest of the file.

## Acknowledged (accepted at `verify_gate`)

The human selected `[C] Continue - accept the open points, go to review` at `verify_gate`; the following blocked items from `tasks/verify.md` are recorded as acknowledged rather than Required:

- **Spec Criterion 2 (readable Cinderella sentence):** None of the four planned runs (R0–R3) produced a sentence terminator or a readable sentence under the `val_loss`-selected checkpoint within 20 epochs; execution stopped at Checkpoint C per `tasks/plan.md`.
- **Spec Criterion 3 & Task 7 (`README.md`):** No passing run exists to document in `README.md`, and its pre-existing "Lokaler Chat" section still mentions an included checkpoint not present in the repository.
- **Human sentence confirmation:** Pending a passing run.
