# ADR-0001: Train character-level nested_gravity from scratch for specialist QA

## Status
Accepted

## Date
2026-12-29

## Context
Issue #5 asks for a small language model that answers German domain questions in the existing local chat (`chat_app.py`) within a defined knowledge area, including explicit abstention on unanswerable questions.

Key project context and constraints established in `tasks/questions.md`, `SPEC-specialist.md`, and `tasks/plan.md`:
- **Existing architecture:** The repository implements the character-level `NestedGravitationalLM` (`models/nested_gravity.py`) along with GRU and Transformer baselines, previously evaluated on synthetic tasks (`copy`, `associative_recall`, `brackets`) and character-level continuation of `data/cinderella_expanded.txt` (`configs/cinderella.yaml`), where runs R0–R3 had not yet produced a complete readable sentence.
- **Knowledge scope (Q1-A):** German single-turn questions about characters and plot exclusively from the first story ("Cinderella - Erste Erzählung") in `data/cinderella_expanded.txt`.
- **Quality & abstention targets (Q3-A, Q4-A):** At least 8 of 10 unseen paraphrases of known facts answered correctly (short phrases allowed) and 4 of 4 unanswerable questions (2 off-topic, 2 missing details) answered with an explicit abstention (`"Das weiß ich nicht."`), evaluated once on a held-out test split with `top_k=1`, `temperature=0.2`, `max_new_tokens=128`.
- **Compute & dependency constraints (Q5-A, `SPEC-specialist.md`):** At most 1,000,000 parameters, 1,200 optimization steps on CPU with at most 16 examples per step, no external pretrained weights, and no new runtime dependencies beyond `requirements.txt` (`torch>=2.6.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`).

## Decision
Train the existing character-level `NestedGravitationalLM` from scratch (`seed=42`, random initialization, `models/nested_gravity.py` unchanged) on a newly derived, single-domain question-answering dataset (`data/specialist/{train,val,test}.jsonl`, 112 / 14 / 14 pairs covering 10 facts and 40 abstention examples), configured via `configs/specialist.yaml` (596,365 parameters with `hidden_dim=192`, 20 epochs × 60 steps = 1,200 steps, batch size 16). Keep checkpoint selection by lowest validation loss, allow at most three budgeted full runs (S1–S3), and evaluate the held-out test split once.

## Alternatives Considered

### Fine-tune a small pretrained language model locally (Q2-B)
- **Pros:** Pretrained subword tokenization and German language priors would substantially improve paraphrase generalization and fluent abstention on small QA datasets.
- **Cons:** Requires external pretrained weights, license verification, new runtime dependencies (e.g., tokenizer/model libraries), and typically exceeds the 1M-parameter / 1,200-CPU-step budget (or requires changing to Q5-B: up to 10M parameters and 10,000 steps). Does not test the repository's own `nested_gravity` architecture.
- **Rejected:** Violates the zero-new-dependency and project-architecture focus of Q2-A and Q5-A (`tasks/questions.md`, `SPEC-specialist.md`).

### Prompt a small pretrained language model with the reference story in context without training (Q2-C)
- **Pros:** No QA training loop needed; high accuracy expected when the source story fits in context.
- **Cons:** Requires external model weights and runtime dependencies, leaves `train.py` and `nested_gravity` unused, and bypasses local specialization training (`tasks/plan.md` notes that Q2-B or Q2-C invalidates Tasks 2–6).
- **Rejected:** Does not test local training of `nested_gravity` and introduces external model/dependency requirements.

### Expand dataset breadth, corpus size, or training/checkpoint-selection budget (Q3-B/C, Q5-B, alternative selection)
- **Pros:** Larger models/budgets (Q5-B: up to 10M parameters, 10,000 steps) or selecting later checkpoints instead of lowest validation loss (where R1–R3 and S1–S3 already hit minimum validation loss at epoch 1–3 before memorizing/converging on readable text) might produce more fluent answers.
- **Cons:** Exceeds the 20×60 CPU runtime budget (~12–13 minutes per run for 596k parameters on 1 CPU thread), splits 112 training pairs across more facts (fewer paraphrases per fact), or alters the validation-loss selection criterion in `SPEC-specialist.md`.
- **Rejected:** Deferred/excluded by Q1-A, Q3-A, and Q5-A defaults to keep runs reproducible on CPU within ~15–20 minutes and maintain strict validation/test separation.

## Consequences
- **Zero new dependencies and intact model/baselines:** `requirements.txt`, `models/nested_gravity.py`, `configs/cinderella.yaml`, and synthetic task behavior remain unchanged.
- **Low parameter & CPU footprint:** `configs/specialist.yaml` uses 596,365 parameters and completes 1,200 steps in ~748–788 s on CPU (`OMP_NUM_THREADS=1`).
- **Missed quality target in V1 (lasting experimental outcome):** Without subword priors and under lowest-validation-loss checkpoint selection (`best_epoch` 1 or 2 across S1–S3 while training loss fell to `0.0001`–`0.0002`), none of S1–S3 passed validation (3/10, 3/10, 2/10 facts). Selecting S3 by lowest validation loss (`0.1336`) resulted in **0 of 10 facts** and **3 of 4 abstentions** on the single test run (`tasks/runs.md`, `README.md`).
- **Test split exposed and budget consumed:** All 3 budgeted runs (S1–S3) are used and the 14 test questions in `data/specialist/test.jsonl` have been evaluated once; improving answer quality requires re-opening Q2 (pretrained model), Q5 (larger budget), the checkpoint-selection rule, or the training corpus (`SPEC-specialist.md` "Ask first" boundaries).
- **Assumption:** Inferred from `tasks/plan.md` and `SPEC-specialist.md` that keeping `nested_gravity` unmodified and isolating `specialist` from `text` was prioritized over modifying the model architecture (such as masking padding tokens out of `center_values` EMA updates, noted as an open question in `README.md`).
