Verdict: Approve
Commit: 8cdb2fe604cac11c9b6f23ca4b32539c06ef286b

# Five-Axis Code Review — Issue #5 (Specialist Question Answering)

Reviewed `main..HEAD` (`f52d312..8cdb2fe`, clean checkout) against `SPEC-specialist.md`, `tasks/plan.md`, and `tasks/triage.md` (`Route: feature`, `Risk: none`, `Review focus: correctness, performance`, `Build skills: incremental-implementation, test-driven-development, source-driven-development, doubt-driven-development`). No `REVIEW.md` exists on `main`.

## Summary & Verification

- **Tests:** `PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1 python3 -m unittest discover -s tests -v` — 58 tests OK in 17.96 s (28 pre-existing tests untouched, 30 new tests added; no deleted, skipped, or loosened tests).
- **Boundaries & Build Skills:** `data/cinderella_expanded.txt`, `models/`, `requirements.txt`, and all existing test modules are untouched. Commits follow incremental slices (`0480a8d` -> `bd511ca` -> `b531693` -> `f054aea` -> `12ac807` -> run records -> `9dcdeb0`), with the 140 question-answer pairs committed before any training run (`0480a8d` before `bd511ca`). No tracked weights under `outputs/`. Saved checkpoints (`specialist_s1.pt`, `specialist_s2.pt`, `specialist_s3.pt`) and evaluation JSONs match `README.md` and `tasks/runs.md` to 4 decimals.
- **Five-Axis Assessment:**
  1. **Correctness (focus):** Encoding (`question <sep> answer <end>`), shifted targets, answer+end mask, strict split isolation (training never opens `test.jsonl`), chat/eval parity via `TextGenerator`, and existing-task preservation are solid and well tested.
  2. **Readability:** Clean, concise modules and docstrings; clear error messages naming `path:line` on malformed JSONL.
  3. **Architecture:** Shared `load_dataset` in `train.py` cleanly unifies `train.py`, `evaluate.py`, and `visualize.py`; `report.py` excludes `specialist` from copy diagnostics; `chat_app.py` isolates specialist mode cleanly behind `page_for` and `_answer`.
  4. **Security:** `weights_only=True` preserved across loaders; browser UI renders completions via `textContent` (no XSS); static `SPECIALIST_TEXTS` replacement avoids HTML injection; prompt and generation lengths are bounded; `chat_app.py` binds to `127.0.0.1`. Pre-existing base observations (uncapped `Content-Length`, missing HTTP security headers, and `payload.get("prompt")` assuming a JSON object in `chat_app.py:213-216`) are unchanged from `main`.
  5. **Performance (focus):** Dynamic per-batch padding keeps CPU sequence width around 73–79 instead of 256; parameter count (596,365) and budget (1,200 steps x 16) stay well inside Q5. Two minor inefficiencies are noted as Optional below.

## Acknowledged Open Points (Accepted at Verification Gate)

Per human selection `[C] Continue - accept the open points, go to review` at `verify_gate`, the following open points from `tasks/verify.md` are acknowledged and not raised as Required:

- **Success Criterion 2 missed:** 0 of 10 facts answered correctly on the single test run (`specialist_s3.pt`, target 8 of 10); all 3 budgeted runs (S1–S3) are used and the 14 test questions are now exposed.
- **Success Criterion 3 missed:** 3 of 4 abstentions on test (target 4 of 4; „Hatten die Pferde vor der Kutsche Namen?“ answered „Die gute Fee.“), and S3 also answered „Das weiß ich nicht.“ on 9 of 10 answerable questions.
- **Pending human judgement:** The 14 individual test judgements in `README.md` / `tasks/runs.md` have not yet been verified by a human (`tasks/todo.md`).
- **Pre-existing base defects:** `train.py --config configs/default.yaml --task associative_recall` fails on `main` and `HEAD` with `vocab_size: 32` (needs `>= 64`); `visualize.py:58` emits `ResourceWarning: unclosed file` (line unchanged from `main`).

## Findings

### Critical

None.

### Required

None.

### Optional

1. **Optional (Performance): Redundant RNG and full-split permutation per sample in `SpecialistDataset.sample_batch`** — `data/specialist.py:128-131`
   - Inside the per-item loop (`range(first, first + batch_size)`), `np.random.default_rng(self.seed + shuffle).permutation(len(pairs))` is recomputed `batch_size` (16) times per step even though all items in a batch share at most two `shuffle` values (usually one). Measured at ~1.85 s across 1,200 steps (1.5 ms/step vs ~650 ms/step for forward/backward), so it is negligible at 112 pairs, but scales as `O(batch_size * len(pairs))` if the dataset grows.
   - **Fix:** Cache the permutation for the current `shuffle` index inside the loop (compute `np.random.default_rng(self.seed + shuffle).permutation(len(pairs))` only when `shuffle` changes).

2. **Optional (Architecture / Performance): `evaluate.py` loads the specialist checkpoint, dataset, and model twice** — `evaluate.py:48-62`, `evaluate.py:25`
   - `main()` calls `torch.load`, `load_dataset`, `make_model`, and `model.load_state_dict`, and then `evaluate_answers()` instantiates `TextGenerator(Path(checkpoint), **ANSWER_SETTINGS)` which performs the same checkpoint load, dataset validation, and model construction a second time.
   - **Fix:** In the `config.task == "specialist"` branch, construct `TextGenerator(Path(checkpoint), **ANSWER_SETTINGS)` once and compute the split loss using `generator.model` (passing `text_dataset` for the requested `split`), keeping the single `TextGenerator` path while avoiding duplicate I/O and allocation.

3. **Optional (Correctness): Missing `text_path` with `--task specialist` raises `TypeError` instead of a clear validation error** — `train.py:80-81`, `data/specialist.py:72`
   - `config.py:65` defaults `text_path` to `None`. Running `train.py --task specialist` without `--config` or `--text-path` passes `None` into `Path(corpus_path)` (`data/specialist.py:72`), raising `TypeError: expected str, bytes or os.PathLike object, not NoneType` rather than the documented `FileNotFoundError`/`ValueError`.
   - **Fix:** Guard `if not corpus_path: raise ValueError("text_path is required for the specialist task.")` in `train.py:load_dataset` or `SpecialistDataset.load`.

4. **Optional (Correctness / Tests): Two validation/boundary branches lack direct negative tests** — `data/specialist.py:44-46`, `chat_app.py:191`
   - `test_broken_rows_abort` (`tests/test_specialist_data.py:138-153`) does not cover an `unknown*` row with a non-empty `source` or an answer other than `UNKNOWN_ANSWER` (`data/specialist.py:44-46`).
   - `tests/test_specialist_chat.py` tests truncation by `max_new_tokens` but does not cover the `self.config.max_sequence_length - len(token_ids)` cap (`chat_app.py:191`) when `max_new_tokens` exceeds remaining context.
   - **Fix:** Add one subtest in `test_broken_rows_abort` for a malformed `unknown*` row and one unit test in `SpecialistChatTests` with a tight `max_sequence_length`.

### Nit

1. **Nit (Readability):** `train.py:202` — `train_or_eval_epoch` still annotates `text_dataset: CharacterTextDataset | None = None`, whereas `get_batch` (`train.py:92`) was updated to `CharacterTextDataset | SpecialistDataset | None = None`. Update line 202 to match.
2. **Nit (Security / Docs):** `README.md:60-62` — The untrusted-checkpoint warning states that `chat_app.py` reads `text_path` from the checkpoint; with specialist checkpoints it now also reads `specialist_data_dir` (`chat_app.py:120-122`). Mention `specialist_data_dir` alongside `text_path`.
3. **Nit (Performance):** `chat_app.py:182-187` — `_answer` computes `set(question) - set(self.tokenizer.vocab)` before checking `len(question) > longest`. Checking the length limit first avoids scanning oversized input strings before rejecting them.
4. **Nit (Architecture):** `report.py:47-60` — `parse_experiment_name` matches `copy`, `associative_recall`, `brackets`, and `text`, but not `(.+)_(specialist)_qa$`. `load_results` overrides `model`/`task` from `summary["config"]`, so current runs work, but adding the `specialist_qa` regex keeps the fallback parser consistent with `train.py:experiment_name`.
