ADR: not needed

## Evaluated Scope

- Base branch: `main` (`209a20f`)
- Diff inspected: `git diff main...HEAD` (`config.py`, `configs/cinderella.yaml`, `data/text_data.py`, `models/nested_gravity.py`, `train.py`, `tests/test_causality.py`, `tests/test_chat_app.py`, `tests/test_shapes.py`, `tests/test_training.py`)
- Planning & context files inspected: `SPEC.md`, `tasks/plan.md`, `tasks/triage.md`, `tasks/questions.md`, `tasks/runs.md`, `tasks/verify.md`, `tasks/review.md`, `README.md`
- Existing ADRs: none (`docs/` and `.adr-dir` do not exist on `main` or `HEAD`).

## Criteria Assessment

None of the eight ADR criteria applies:

1. **Dependencies:** No new runtime framework, library, service, or external API was added (`requirements.txt` unchanged; `data/text_data.py` uses Python stdlib `re`).
2. **Data:** No new data store, schema migration, or export/file format was introduced. `NestedGravitationalLM` preserves the `center_values` buffer name and shape `(num_centers, hidden_dim)` in `state_dict` (`models/nested_gravity.py`) so existing checkpoints remain loadable without migration. `data/cinderella_expanded.txt` is unchanged.
3. **Interfaces:** No new or breaking HTTP API, CLI flag, event, or configuration format was introduced (`chat_app.py` and `train.py` CLI arguments are unchanged; `config.py` still uses the flat `key: value` format). The two new `ExperimentConfig` fields (`text_anchor_fraction: float = 0.0`, `normalize_local_force: bool = False`) default to no-op/off values, preserving existing configs and model behavior.
4. **Security and privacy:** No authentication, authorization, secret-handling, or personal-data changes (`CharacterTextDataset.__post_init__` in `data/text_data.py` only validates `0.0 <= anchor_fraction <= 1.0`).
5. **Infrastructure and operations:** No hosting, deployment, environment, CI/CD, monitoring, or scaling changes (`.devcontainer`, `.gitignore`, and `outputs/` tracking are unchanged).
6. **Structure:** No new module boundaries, cross-cutting architectural patterns, caching, concurrency, or error-handling strategies were introduced. Keeping per-sequence `center_values` during `NestedGravitationalLM.forward` with batch-mean write-back (`models/nested_gravity.py`) fixes batch-row cross-talk inside the existing model so batched training matches single-sequence chat inference.
7. **Deviation:** No existing ADR or documented convention is superseded (defaults `text_anchor_fraction: 0.0` and `normalize_local_force: false` match the repository's checkpoint-compatibility convention noted for `use_nested_bridges: false` in `README.md`).
8. **Trade-off:** All behavioral changes (`epochs: 20` and `learning_rate: 0.003` in `configs/cinderella.yaml`, `text_anchor_fraction: 0.25` in `data/text_data.py`, `normalize_local_force: true` in `models/nested_gravity.py`, and per-sequence `center_values` inside `NestedGravitationalLM`) are localized, backwards-compatible, and easily reversible by a future contributor without data migration or re-opening an architectural boundary. Deferred proposals in `tasks/runs.md` (changing checkpoint selection or enlarging the corpus) were not implemented.

## Written ADRs

None.
