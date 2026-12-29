ADR: needed

## Evaluated Scope

- Base branch: `main` (`f52d312`)
- Diff inspected: `git diff main...HEAD` (`SPEC-specialist.md`, `config.py`, `configs/specialist.yaml`, `data/specialist.py`, `data/specialist/{train,val,test}.jsonl`, `train.py`, `chat_app.py`, `evaluate.py`, `visualize.py`, `report.py`, `README.md`, `tests/test_specialist_*.py`, `tasks/*`)
- Planning & context files inspected: `SPEC.md`, `SPEC-specialist.md`, `tasks/plan.md`, `tasks/triage.md`, `tasks/questions.md`, `tasks/runs.md`, `tasks/review.md`
- Existing ADRs: none on `main` (`docs/` and `.adr-dir` did not exist; `main:tasks/adr.md` recorded `ADR: not needed` for Issue #3).

## Criteria Assessment

1. **Dependencies:** Does not apply — `requirements.txt` is unchanged; no new runtime library, framework, service, or external API was added.
2. **Data:** Applies — `data/specialist/{train,val,test}.jsonl` and `data/specialist.py` introduce a new 4-field JSONL dataset format (`question`, `answer`, `fact`, `source`), canonical abstention encoding (`"Das weiß ich nicht."` with empty `source`), fail-fast validation without fallback, `evaluate.py` specialist JSON output (`answers` array), and specialist checkpoints storing `"vocab"` (`train.py`, verified by `chat_app.py`).
3. **Interfaces:** Applies (minor/additive) — `train.py` and `evaluate.py` add `--task specialist`, `config.py` adds `specialist_data_dir`, `configs/specialist.yaml` defines the specialist profile, and `chat_app.py` switches to stateless single-question mode with new validation errors (128-char limit, unsupported characters) when loading a specialist checkpoint carrying `"vocab"`.
4. **Security and privacy:** Does not apply — no authentication, authorization, secret-handling, or personal-data rules were added or changed (`weights_only=True` was already in place).
5. **Infrastructure and operations:** Does not apply — no hosting, deployment, environment, CI/CD, monitoring, or scaling changes were made.
6. **Structure:** Applies — `data/specialist.py` (`SpecialistDataset`) and `train.py` (`load_dataset`) establish a new task/dataset module boundary and architectural pattern: out-of-inventory virtual tokens (`separator_id`, `end_id`), answer-only `target_mask`, strict split isolation (`train`-only inventory, test split never opened during training), fail-fast data loading, and unifying `evaluate.py` answer generation through `chat_app.TextGenerator`.
7. **Deviation:** Does not apply — no existing ADR exists to supersede; `SPEC-specialist.md` is an explicit delta profile alongside `SPEC.md` that leaves `text` and synthetic tasks intact.
8. **Trade-off:** Applies — `tasks/questions.md`, `SPEC-specialist.md`, and `tasks/plan.md` chose training character-level `nested_gravity` from scratch on 112/14/14 derived QA pairs within <=1M parameters and 1,200 CPU steps (Q2-A, Q5-A) over fine-tuning or prompting a pretrained small LLM (Q2-B/C) or raising the budget (Q5-B), and chose lowest-validation-loss checkpoint selection with a single-use test split; this avoided external weights/dependencies but produced 0/10 test facts and 3/4 test abstentions (`tasks/runs.md`, `README.md`), consuming the 3-run budget and exposing the test split.

## Written ADRs

- [docs/decisions/0001-train-character-level-nested-gravity-from-scratch-for-specialist-qa.md](docs/decisions/0001-train-character-level-nested-gravity-from-scratch-for-specialist-qa.md) (`Status: Proposed`, Refs #5)
- [docs/decisions/0002-encode-specialist-qa-with-out-of-inventory-tokens-and-shared-inference.md](docs/decisions/0002-encode-specialist-qa-with-out-of-inventory-tokens-and-shared-inference.md) (`Status: Proposed`, Refs #5)
