ADR: not needed

## Evaluated Scope

- Base branch: `main` (`209a20f`)
- Diff inspected: `git diff main...HEAD` (`chat_app.py`, `config.py`, `configs/cinderella.yaml`, `data/text_data.py`, `models/nested_gravity.py`, `requirements.txt`, `train.py`, `tests/test_causality.py`, `tests/test_chat_app.py`, `tests/test_shapes.py`, `tests/test_training.py`, `README.md`, `SPEC.md`, `tasks/*`)
- Planning & context files inspected: `SPEC.md`, `tasks/plan.md`, `tasks/triage.md`, `tasks/questions.md`, `tasks/runs.md`, `tasks/fix-rounds.md`, `tasks/review.md`, `tasks/ship/security-auditor.md`
- Existing ADRs: none (`docs/` and `.adr-dir` do not exist on `main` or `HEAD`).

## Criteria Assessment

None of the eight ADR criteria applies:

1. **Dependencies:** No new runtime framework, library, service, or external API was added, nor was any replaced. `requirements.txt` adds a minimum version floor `torch>=2.6.0` within the existing PyTorch 2.x major version to address CVE-2025-32434; `data/text_data.py` uses Python stdlib `re`.
2. **Data:** No new data store, schema migration, or export/file format was introduced. `NestedGravitationalLM` preserves the `center_values` buffer name and shape `(num_centers, hidden_dim)` in `state_dict` (`models/nested_gravity.py`), so existing checkpoints remain loadable without migration. `data/cinderella_expanded.txt` is unchanged.
3. **Interfaces:** No new or breaking HTTP API, CLI flag, event, or configuration format was introduced (`chat_app.py` endpoints and CLI flags in `chat_app.py` and `train.py` are unchanged; `config.py` still uses the flat `key: value` format). The two new `ExperimentConfig` fields (`text_anchor_fraction: float = 0.0`, `normalize_local_force: bool = False`) default to no-op/off values, preserving existing configs and model behavior. Switching `torch.load` in `chat_app.py` to `weights_only=True` matches `evaluate.py` and `visualize.py` for valid checkpoints produced by `train.py`.
4. **Security and privacy:** No authentication, authorization, secret-handling, or personal-data rules were added or changed. Hardening `chat_app.py` and `tests/test_training.py` to pass `weights_only=True` to `torch.load` (aligned with `evaluate.py` and `visualize.py`) and requiring `torch>=2.6.0` in `requirements.txt` fixes an unsafe pickle deserialization bug inside the existing checkpoint-loading pattern.
5. **Infrastructure and operations:** No hosting, deployment, environment, CI/CD, monitoring, or scaling changes were made (`.devcontainer`, `.gitignore`, and `outputs/` tracking are unchanged).
6. **Structure:** No new module boundaries, architectural patterns, caching, concurrency, or error-handling strategies for other parts to follow were introduced. Keeping per-sequence `center_values` during `NestedGravitationalLM.forward` with batch-mean write-back (`models/nested_gravity.py`) fixes batch-row cross-talk inside the existing model so batched training matches single-sequence chat inference.
7. **Deviation:** No existing ADR or documented convention is superseded (defaults `text_anchor_fraction: 0.0` and `normalize_local_force: false` match the checkpoint-compatibility convention noted for `use_nested_bridges: false` in `README.md`, and `weights_only=True` matches `evaluate.py` and `visualize.py`).
8. **Trade-off:** All behavioral changes (`epochs: 20` and `learning_rate: 0.003` in `configs/cinderella.yaml`, `text_anchor_fraction: 0.25` in `data/text_data.py`, `normalize_local_force: true` in `models/nested_gravity.py`, per-sequence `center_values` inside `NestedGravitationalLM`, `weights_only=True` in `chat_app.py`, and `torch>=2.6.0` in `requirements.txt`) are localized, backwards-compatible, and reversible without data migration or re-opening an architectural boundary.

## Written ADRs

None.
