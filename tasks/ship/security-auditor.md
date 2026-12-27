## Security Audit Report

### Scope & Audit Context

- **Branch / Commit Range:** `main..HEAD` (`58bb697..484244e`, Issue #3 — Cinderella training profile)
- **Files Modified in This Run:** `config.py`, `configs/cinderella.yaml`, `data/text_data.py`, `models/nested_gravity.py`, `train.py`, `tests/test_causality.py`, `tests/test_chat_app.py`, `tests/test_shapes.py`, `tests/test_training.py`, `README.md`, `SPEC.md`, and `tasks/*`
- **Adjacent Exercised / Documented Surface Audited:** `chat_app.py`, `evaluate.py`, `visualize.py`, `requirements.txt`, `.devcontainer/devcontainer.json`
- **Baseline Frameworks:** OWASP Top 10 (2021), OWASP Top 10 for LLM Applications (2025), STRIDE threat modeling, secrets & dependency CVE review

### Threat Model (Trust Boundaries & STRIDE)

| Trust Boundary | Untrusted Input | STRIDE Threats Analyzed |
|---|---|---|
| **TB-1: YAML Config & CLI** (`configs/*.yaml` -> `config.py:72-105` -> `train.py:242`) | Config files (`text_anchor_fraction`, `normalize_local_force`, `text_path`, `output_root`) | **Tampering / DoS:** Loose `_coerce_value` typing accepts `bool` for `anchor_fraction` and quoted `"false"` as truthy for `normalize_local_force`; pre-existing `hasattr` check allows overwriting `ExperimentConfig` methods. |
| **TB-2: Text Corpus Ingestion** (`data/text_data.py:45-95`) | Local text file at `text_path` | **Denial of Service:** Quadratic backtracking regex (ReDoS) in `paragraph_starts` re-executed every training step (`data/text_data.py:73,87`). **Tampering/Integrity (LLM04):** Pre-existing silent fallback to `DEFAULT_TEXT` when `text_path` is missing (`data/text_data.py:48-52`). |
| **TB-3: Model Forward Pass** (`models/nested_gravity.py:116-363`) | Batched token sequences | **Information Disclosure:** Previously shared `center_values` leaked hidden state across batch rows; **remediated** in `c45f820` via per-sequence `center_values`. **DoS:** Normalized local force denominator safely clamped via `.clamp_min(1e-8)`. |
| **TB-4: Checkpoint Deserialization** (`train.py:287` -> `tests/test_training.py:282`, `chat_app.py:92`, `evaluate.py:24`, `visualize.py:42`) | `.pt` checkpoint files and embedded `config["text_path"]` | **Elevation of Privilege (RCE):** `tests/test_training.py:282` omits `weights_only=True`; pre-existing `chat_app.py:92` explicitly sets `weights_only=False` (arbitrary code execution via `pickle`); unpinned `torch` in `requirements.txt` allows `torch<=2.5.1` (CVE-2025-32434). **Info Disclosure:** `chat_app.py:97` reads arbitrary `config.text_path` from checkpoints. |
| **TB-5: Local HTTP Chat Server** (`chat_app.py:128-198`, pre-existing) | HTTP requests to `127.0.0.1:<port>/api/generate` | **DoS / CSRF (LLM10):** Unbounded `Content-Length` and prompt size, no `Content-Type: application/json` check (permits cross-site `no-cors` `text/plain` POSTs to localhost), missing browser security headers. **XSS (LLM05):** Mitigated (`textContent` used at `chat_app.py:61`). |

### Summary

- **Critical:** 0
- **High:** 1 *(0 introduced in `main..HEAD`; 1 pre-existing in directly exercised/documented `chat_app.py`)*
- **Medium:** 2 *(1 introduced in `main..HEAD`; 1 pre-existing in `requirements.txt`)*
- **Low:** 3 *(2 introduced in `main..HEAD`; 1 pre-existing in `chat_app.py`)*

**Secrets, Auth & Dependencies Check:**
- **Secrets Handling:** Clean. Zero credentials, API keys, tokens, private keys, or personal host paths found across `git diff main..HEAD`. Untracked training checkpoints (`outputs/checkpoints/cinderella_r*.pt`) remain excluded by `.gitignore`.
- **Authentication & Authorization:** Not applicable to the diff (local CLI training & localhost-only POC; no auth endpoints added). Localhost CSRF/DoS hardening in `chat_app.py` is tracked below.
- **Dependencies & CVEs:** No new dependencies were introduced in this run (`requirements.txt` unchanged; `data/text_data.py` uses Python stdlib `re`). However, unpinned `torch` in `requirements.txt` fails to prevent installation/use of `torch<=2.5.1`, which is vulnerable to **CVE-2025-32434** (see Medium finding below).

---

### Findings

#### [HIGH] Arbitrary Code Execution via Unsafe `torch.load(..., weights_only=False)` in Chat Loader *(Pre-existing; directly exercised & documented in this run)*

- **Location:** `chat_app.py:92` (pre-existing on `main`; exercised by `tests/test_chat_app.py:48-65` and documented for end users in `README.md:36-57`)
- **Category:** CWE-502 (Deserialization of Untrusted Data) / OWASP A08:2021 (Software and Data Integrity Failures) / OWASP LLM03 (Supply Chain)
- **Description:** `TextGenerator.__init__` loads checkpoints using `torch.load(checkpoint_path, map_location="cpu", weights_only=False)`. Setting `weights_only=False` invokes Python's unrestricted `pickle` deserializer. Because `train.py:287` only saves tensors and plain Python primitives (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`), `weights_only=False` is unnecessary—both `evaluate.py:24` and `visualize.py:42` already load identical checkpoints safely with `weights_only=True`.
- **Impact:** If a user runs `python chat_app.py --checkpoint <file>.pt` on a shared, downloaded, or tampered checkpoint, an attacker achieves arbitrary code execution with the local user's privileges.
- **Exploitation scenario:** A crafted `.pt` file containing a pickle object with a custom `__reduce__` hook executes arbitrary OS commands immediately inside `torch.load(...)` during `TextGenerator` initialization, before the checkpoint schema check at `chat_app.py:93` or model loading ever runs.
- **Recommendation:** Switch `chat_app.py:92` to `weights_only=True` (and pin `torch>=2.6.0` in `requirements.txt` to close CVE-2025-32434):

```python
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
```

---

#### [MEDIUM] Quadratic Regular Expression Denial of Service (ReDoS) in `CharacterTextDataset.paragraph_starts` *(Introduced in `main..HEAD`)*

- **Location:** `data/text_data.py:70-74`, `data/text_data.py:86-88` (introduced in `2b77439`, updated in `6437164`)
- **Category:** CWE-1333 (Inefficient Regular Expression Complexity) / OWASP A06 / OWASP LLM10 (Unbounded Consumption)
- **Description:** `paragraph_starts` scans the entire corpus using `re.finditer(r"(?:\A|\n\s*\n)(?=\S)", self.text)`. Because `\s` matches `\n`, the pattern `\n\s*\n` followed by `(?=\S)` has overlapping character classes and backtracks in $O(n^2)$ time on runs of newlines or blank lines not immediately followed by a non-whitespace character. Worse, `sample_batch` (`data/text_data.py:87`) calls `self.paragraph_starts(max_start + 1)` on every training step (1,200 times in the 20-epoch Cinderella profile where `text_anchor_fraction: 0.25`) without caching or slicing to `length`.
- **Impact:** A user-supplied or untrusted training corpus (`--text-path` or `text_path` in YAML) containing a few kilobytes of consecutive newlines/whitespace stalls CPU training. Empirically measured on `"\n" * n + " "`:
  - `n = 500`: 4.76 ms/call
  - `n = 1,000`: 12.33 ms/call
  - `n = 2,000`: 38.77 ms/call
  - `n = 4,000`: 155.76 ms/call (~3.1 minutes wasted in regex backtracking across 1,200 steps; scales quadratically to hours at ~40 KB).
- **Recommendation:** Replace `\s*` with `[^\S\n]*` (disjoint from `\n`, provably matching the exact same `match.end()` offsets in guaranteed $O(n)$ linear time—measured at 0.20 ms for `n = 4,000`), restrict the scan to `self.text[:length]`, and cache the computed positions once per dataset instance:

```python
_PARAGRAPH_START_RE = re.compile(r"(?:\A|\n[^\S\n]*\n)(?=\S)")

def paragraph_starts(self, length: int) -> np.ndarray:
    """Positions below `length` that open the text or follow a blank line."""
    # `[^\S\n]` excludes `\n`, avoiding quadratic backtracking on newline runs.
    starts = [match.end() for match in _PARAGRAPH_START_RE.finditer(self.text[:length])]
    return np.array(starts, dtype=np.int64)
```

---

#### [MEDIUM] Unpinned Dependencies in `requirements.txt` Allow Known Critical PyTorch CVE (`CVE-2025-32434`) *(Pre-existing; referenced in `README.md` and `SPEC.md`)*

- **Location:** `requirements.txt:1-3` (referenced in `README.md:27`, `SPEC.md:31`)
- **Category:** OWASP A06:2021 (Vulnerable and Outdated Components) / OWASP LLM03 (Supply Chain)
- **Description:** `requirements.txt` declares `torch`, `numpy`, and `matplotlib` without version constraints or package hashes, and no lockfile is committed. While this run's experiments executed on PyTorch `2.16.0+cpu`, installing into or reusing an environment with `torch<=2.5.1` satisfies `requirements.txt` while remaining vulnerable to **CVE-2025-32434** (RCE in `torch.load` even when `weights_only=True` is specified; fixed in PyTorch `2.6.0`). Unpinned packages also expose fresh installs (including `.devcontainer/devcontainer.json:5`) to supply-chain drift.
- **Impact:** Downstream users running `evaluate.py`, `visualize.py`, or a patched `chat_app.py` on `torch<=2.5.1` remain susceptible to arbitrary code execution when loading untrusted checkpoints.
- **Recommendation:** Enforce minimum patched versions in `requirements.txt` and generate a hash-pinned lockfile for reproducible builds:

```text
torch>=2.6.0
numpy>=2.0.0
matplotlib>=3.9.0
```

---

#### [LOW] Missing `weights_only=True` in New Test Checkpoint Loader *(Introduced in `main..HEAD`)*

- **Location:** `tests/test_training.py:282` (added in `417cb1f`)
- **Category:** CWE-502 (Deserialization of Untrusted Data)
- **Description:** `test_training_run_applies_the_profile_flags` calls `torch.load(checkpoint, map_location="cpu")["model_state"]` without `weights_only=True`. On PyTorch `< 2.6`, this defaults to unsafe pickle deserialization and emits deprecation warnings; it is also inconsistent with `evaluate.py:24` and `visualize.py:42`.
- **Impact:** Minimal direct risk because the test loads a checkpoint it just generated in a private `TemporaryDirectory`, but it perpetuates an unsafe loader idiom and fails under stricter lint/SAST rules.
- **Recommendation:** Pass `weights_only=True` explicitly:

```python
state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"]
```

---

#### [LOW] Loose Type Validation for Config Flags (`text_anchor_fraction`, `normalize_local_force`) *(Introduced in `main..HEAD`; builds on pre-existing `config.py` parser)*

- **Location:** `config.py:52`, `config.py:61`, `config.py:72-104`, `data/text_data.py:39-42`, `models/nested_gravity.py:130`
- **Category:** CWE-20 (Improper Input Validation)
- **Description:** `build_config` (`config.py:102-104`) copies YAML values onto `ExperimentConfig` using `hasattr`/`setattr` without checking declared field types:
  1. Setting `text_anchor_fraction: true` in YAML produces a Python `bool`. Because `bool` subclasses `int`, `0.0 <= self.anchor_fraction <= 1.0` (`data/text_data.py:41`) silently accepts `True` (anchoring 100% of every batch) instead of rejecting a non-numeric type.
  2. Setting `normalize_local_force: "false"` (quoted) parses via `ast.literal_eval` as the string `"false"`, which evaluates truthy in `if self.normalize_local_force:` (`models/nested_gravity.py:130`), silently flipping the flag on.
  3. Pre-existing: `hasattr(config, key)` matches methods like `to_dict` rather than restricting keys to `dataclasses.fields(ExperimentConfig)`.
- **Impact:** Silent misconfiguration or `TypeError` crashes when loading untrusted or hand-edited YAML configs.
- **Recommendation:** Reject `bool` in `CharacterTextDataset.__post_init__` and restrict `build_config` to declared dataclass fields with type validation:

```python
# data/text_data.py
def __post_init__(self) -> None:
    if isinstance(self.anchor_fraction, bool) or not isinstance(self.anchor_fraction, (int, float)):
        raise TypeError(f"anchor_fraction must be a float between 0 and 1, got {type(self.anchor_fraction).__name__}")
    if not 0.0 <= self.anchor_fraction <= 1.0:
        raise ValueError(f"anchor_fraction must be between 0 and 1, got {self.anchor_fraction}")
```

```python
# config.py
from dataclasses import asdict, dataclass, fields
ALLOWED_FIELDS = {field.name for field in fields(ExperimentConfig)}
for key, value in load_config_file(config_path).items():
    if key in ALLOWED_FIELDS:
        setattr(config, key, value)
```

---

#### [LOW] Localhost Chat Server Lacks Request Caps, `Content-Type` Enforcement, Security Headers, and Safe Tokenizer Loading *(Pre-existing; documented in `README.md`)*

- **Location:** `chat_app.py:97`, `chat_app.py:114`, `chat_app.py:128-167` (pre-existing on `main`; documented in `README.md:36-57`)
- **Category:** CWE-400 (Uncontrolled Resource Consumption) / CWE-352 (CSRF) / OWASP LLM10 (Unbounded Consumption)
- **Description:** Although `chat_app.py` binds exclusively to `127.0.0.1` (`chat_app.py:194`), it has four defense-in-depth gaps:
  1. `do_POST` (`chat_app.py:141-142`) reads `int(self.headers.get("Content-Length", "0"))` bytes with no upper bound and imposes no maximum prompt length.
  2. `do_POST` does not verify `Content-Type: application/json` or `Host` / `Origin`. A malicious website visited in the same browser can issue a `no-cors` `POST` with `Content-Type: text/plain` and a JSON body to `http://127.0.0.1:8000/api/generate` without triggering a CORS preflight, driving CPU-intensive inference.
  3. Responses omit `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and `X-Frame-Options: DENY`.
  4. `TextGenerator.__init__` (`chat_app.py:97`) reads `self.config.text_path` from the checkpoint without restricting paths to the project directory, allowing an untrusted checkpoint to read an arbitrary local UTF-8 file to derive the tokenizer vocabulary (with character membership observable via `chat_app.py:114`).
- **Impact:** Local CPU/memory exhaustion triggered from any open browser tab while `chat_app.py` is running, or local file character-set probing via an untrusted checkpoint.
- **Recommendation:** Cap `Content-Length` (e.g., 16 KB) and prompt length, require `Content-Type` starting with `application/json` (forces browser CORS preflight), validate `Host` is `127.0.0.1:<port>` / `localhost:<port>`, add `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and a strict `Content-Security-Policy`, and persist `tokenizer.vocab` directly in the checkpoint instead of reading `config.text_path` at inference time.

---

### Positive Observations

- **Cross-Batch Information Leakage Fixed (`models/nested_gravity.py:134-149, 183, 354-357`):** Isolating `center_values` per sequence `(batch_size, num_centers, hidden_dim)` during `forward()` eliminates cross-row state mixing in batched execution (verified by `tests/test_causality.py:55-70`) and restricts buffer write-back strictly to `self.training`, preventing inference-time state mutation across concurrent requests.
- **Safe Boundary Validation & Numerical Guardrails (`data/text_data.py:39-42`, `models/nested_gravity.py:130`):** `CharacterTextDataset.__post_init__` explicitly handles `NaN`, `±inf`, and out-of-range values for `anchor_fraction`; `_combine_local_force` clamps the kernel sum denominator with `.clamp_min(1e-8)`, preventing divide-by-zero / `NaN` propagation.
- **No `eval` / Unsafe YAML Parser Introduced (`config.py:72-95`):** Config parsing continues to rely on `ast.literal_eval` over flat `key: value` lines rather than `yaml.load`, avoiding arbitrary object deserialization from YAML configs.
- **Safe Output Rendering in Chat UI (`chat_app.py:61`) & Static Report (`report.py:216-226`):** Model completions are rendered via `textContent` (preventing DOM XSS / OWASP LLM05), and `report.py` escapes interpolated values with `html.escape`.
- **Clean Secret Hygiene & No New Attack Surface:** No secrets, tokens, or external network calls were added; `tests/test_chat_app.py` now builds ephemeral checkpoints inside `TemporaryDirectory` instead of relying on pre-built weights.
- **Transparent Operational Caveats (`README.md:107-110`):** Documentation explicitly warns operators about the silent fallback to `DEFAULT_TEXT` when `text_path` is missing and metric file overwrites.

---

### Recommendations

1. **Before releasing / merging:**
   - Fix the quadratic ReDoS in `data/text_data.py:73` by switching `\n\s*\n` to `\n[^\S\n]*\n` and slicing/caching `paragraph_starts` (in-diff Medium).
   - Add `weights_only=True` to `tests/test_training.py:282` (in-diff Low) and `chat_app.py:92` (pre-existing High), and constrain `torch>=2.6.0` in `requirements.txt` (pre-existing Medium).
2. **Next sprint / defense-in-depth:**
   - Harden `config.py:build_config` to validate keys against `dataclasses.fields(ExperimentConfig)` and enforce field types (`bool` vs `float`, quoted booleans), and fail fast instead of silently falling back to `DEFAULT_TEXT` when an explicit `text_path` is missing (`data/text_data.py:48-52`).
   - Add body-size caps, `Content-Type: application/json` enforcement, `Host` validation, security headers, and checkpoint-embedded tokenizer vocabularies to `chat_app.py`.
   - Use `!r` quoting consistently in `tests/test_chat_app.py:38-39` (matching `tests/test_training.py:275-276`) so test paths containing quotes or special characters cannot corrupt generated test configs.
   - Add a CI security check (`pip-audit` or `osv-scanner` against a lockfile, plus `bandit` / `ruff` security rules) to catch unsafe deserialization (`S301`/`torch.load`) and vulnerable dependencies automatically.
