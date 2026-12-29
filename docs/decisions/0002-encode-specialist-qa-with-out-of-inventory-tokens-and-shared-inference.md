# ADR-0002: Encode specialist QA with out-of-inventory tokens and shared chat inference

## Status
Accepted

## Date
2026-12-29

## Context
Issue #5 adds a single-turn question-answering task (`specialist`) alongside the existing continuous text-continuation task (`text`) and synthetic tasks (`copy`, `associative_recall`, `brackets`), while keeping `models/nested_gravity.py` and existing `text` checkpoints compatible.

In `main`:
- `CharacterTextDataset` (`data/text_data.py`) builds a character inventory from `data/cinderella_expanded.txt` (57 characters; missing `?`, `Ä`, `Ö`, `!`, `q`, `x`, `y`, and digits), splits the text continuously 80/10/10, and silently falls back to `FALLBACK_TEXT` if `text_path` is missing.
- `evaluate.py` only computed loss/accuracy and generated no text answers.
- `chat_app.py` continued prompts autoregressively without stop tokens or prompt-isolation boundaries.

`SPEC-specialist.md` requires pair-level 80/10/10 splits without question overlap across splits, no fallback data on missing/invalid files, no user-typeable internal delimiters, loss computed only on answers, stateless per-question chat inference, and identical answers between `evaluate.py` and `chat_app.py`.

## Decision
1. **JSONL dataset contract (`data/specialist.py`, `data/specialist/{train,val,test}.jsonl`):** Store QA pairs as UTF-8 JSONL rows with four required string fields (`question`, `answer`, `fact`, `source`). Rows with `fact` starting with `"unknown"` must have empty `source` and `answer == "Das weiß ich nicht."`; all other rows must cite a literal substring `source` from the first story in `data/cinderella_expanded.txt` (before `"Cinderella - Zweite Erzählung"`). `SpecialistDataset.load` fails fast with `FileNotFoundError` or `ValueError` (naming `path:line`) rather than using fallback text.
2. **Inventory isolation & checkpoint verification (`data/specialist.py`, `train.py`, `chat_app.py`):** Build `CharacterTokenizer` strictly from `corpus + train.jsonl` (never `val.jsonl` or `test.jsonl`) and pass explicit `splits` to `train.load_dataset` so training never opens `test.jsonl`. Store `"vocab": text_dataset.tokenizer.vocab` inside specialist checkpoints and verify it on load in `chat_app.py`.
3. **Out-of-inventory virtual tokens & answer-only loss masking (`data/specialist.py`):** Encode each pair as `question <separator> answer <end>`, where `separator_id = len(vocab)` and `end_id = len(vocab) + 1` (`vocab_size = len(vocab) + 2`). Right-pad batches with `end_id`, shift targets by one (`targets_are_aligned = True`), and set `target_mask = True` solely over `answer` tokens plus `end_id`.
4. **Shared single-turn inference path (`chat_app.py`, `evaluate.py`):** Route both `evaluate.py --task specialist` and `chat_app.py` through `chat_app.TextGenerator`. For specialist checkpoints, `chat_app.page_for` switches the UI copy to question mode, and `TextGenerator._answer` rejects empty input, unknown characters, or questions exceeding `max_sequence_length // 2` (128 characters), bans `separator_id`, and stops at `end_id` or remaining context/token limit. `report.py` excludes `task == "specialist"` from `nested_diagnostics`.

## Alternatives Considered

### Use printable ASCII/Unicode delimiter characters inside `CharacterTokenizer.vocab` (e.g., `\n` or `###`)
- **Pros:** Keeps `vocab_size` equal to `len(tokenizer.vocab)` without special IDs above the character table.
- **Cons:** Users could type the separator or end sequence directly in `/api/generate`, breaking prompt/answer isolation; requires escaping or stripping sequences in post-processing (forbidden by `SPEC-specialist.md` "Never do").
- **Rejected:** Appending `separator_id` and `end_id` beyond `len(vocab)` guarantees users cannot type control tokens and eliminates post-hoc string stripping.

### Train loss across the full `question <sep> answer <end>` sequence or modify `NestedGravitationalLM` for padding masks
- **Pros:** Standard autoregressive loss requires no `target_mask` offset logic; modifying `NestedGravitationalLM.forward` to accept an attention/EMA padding mask would prevent `end_id` padding from updating `center_values`.
- **Cons:** Computing loss on question tokens wastes model capacity on predicting input prompts; changing `NestedGravitationalLM.forward` signatures risks affecting `text` and synthetic baselines.
- **Rejected:** Answer-only `target_mask` leaves `models/nested_gravity.py` untouched while focusing optimization on answers and termination (`tasks/plan.md`).

### Separate generation function in `evaluate.py`
- **Pros:** Avoids `evaluate.py` importing `chat_app.TextGenerator`.
- **Cons:** Risks subtle drift in tokenization, banned tokens, context limits, or stopping rules between evaluation and the HTTP chat server.
- **Rejected:** `SPEC-specialist.md` explicitly mandates that `evaluate.py` and `chat_app.py` share the same encoding and generation path.

## Consequences
- **Strict split & checkpoint contracts:** Specialist checkpoints are tied to `"vocab"` and `specialist_data_dir` (`config.py`); changing `data/cinderella_expanded.txt` or `data/specialist/train.jsonl` in a way that changes the character inventory makes `chat_app.py` refuse existing specialist checkpoints on load. Existing `text` and synthetic checkpoints remain unaffected.
- **Input constraints in chat:** Questions longer than 128 characters (`max_sequence_length // 2`) or containing characters absent from `corpus + train.jsonl` (such as `!`, `Ä`, `Ö`, or digits) are rejected with HTTP 400 rather than substituted or truncated (`chat_app.py`).
- **Padding interaction with `center_values`:** Because `models/nested_gravity.py` was left unchanged, right-padding tokens (`end_id`) in variable-length specialist batches still contribute to `center_values` updates during training (`README.md` notes whether this harms answer quality remains open).
- **Duplicate load in `evaluate.py`:** Delegating to `TextGenerator(Path(checkpoint), ...)` while also loading the model in `evaluate.py:main` loads the specialist checkpoint and dataset twice during evaluation (noted as an optional optimization in `tasks/review.md`).
- **Assumption:** Using a single canonical `"vocab"` list check in checkpoints (instead of hashing `train.jsonl` contents) assumes `train.jsonl` modifications that add/remove characters are caught via `vocab` mismatch, whereas edits preserving the exact character set would load without error.
