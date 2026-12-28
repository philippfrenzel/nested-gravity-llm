## Security Audit Report

### Scope & Audit Context

- **Branch / Commit Range:** `main..HEAD` (`58bb697..0368be1`, Issue #3 — Cinderella training profile, including ship-blocker fix round `f4fcfe9..f414890`)
- **Files Modified in This Run:** `chat_app.py`, `config.py`, `configs/cinderella.yaml`, `data/text_data.py`, `models/nested_gravity.py`, `requirements.txt`, `train.py`, `tests/test_causality.py`, `tests/test_chat_app.py`, `tests/test_shapes.py`, `tests/test_training.py`, `README.md`, `SPEC.md`, and `tasks/*`
- **Adjacent Exercised / Referenced Surface Audited:** `evaluate.py`, `visualize.py`, `report.py`, `.devcontainer/devcontainer.json`
- **Baseline Frameworks:** OWASP Top 10 (2021), OWASP Top 10 for LLM Applications (2025), STRIDE threat modeling, secrets & dependency CVE review

### Threat Model (Trust Boundaries & STRIDE)

| Trust Boundary | Untrusted Input | STRIDE Threats Analyzed |
|---|---|---|
| **TB-1: YAML Config & CLI** (`configs/*.yaml` -> `config.py:72-105` -> `train.py:242`) | Config files (`text_anchor_fraction`, `normalize_local_force`, `text_path`, `output_root`) | **Tampering / DoS:** Loose `_coerce_value` typing accepts `bool` for `text_anchor_fraction` and quoted `"false"` as truthy for `normalize_local_force`; pre-existing `hasattr` check allows overwriting `ExperimentConfig` methods such as `to_dict`. |
| **TB-2: Text Corpus Ingestion** (`data/text_data.py:45-95`) | Local text file at `text_path` | **Denial of Service:** Quadratic backtracking regex (ReDoS) in `paragraph_starts` re-executed every training step (`data/text_data.py:73, 87`). **Tampering / Integrity (LLM04):** Pre-existing silent fallback to `DEFAULT_TEXT` when `text_path` is missing (`data/text_data.py:48-52`, documented in `README.md:114-115`). |
| **TB-3: Model Forward Pass** (`models/nested_gravity.py:116-363`) | Batched token sequences | **Information Disclosure:** Previously shared `center_values` leaked hidden state across batch rows; **remediated** in `c45f820` via per-sequence `center_values`. **DoS:** Normalized local force denominator safely clamped via `.clamp_min(1e-8)`. |
| **TB-4: Checkpoint Deserialization** (`train.py:287` -> `chat_app.py:94`, `evaluate.py:24`, `visualize.py:43`, `tests/test_training.py:284`) | `.pt` checkpoint files and embedded `config` (`text_path`, model dimensions) | **Elevation of Privilege (RCE):** Unrestricted pickle deserialization (`weights_only=False`) in `chat_app.py` and default `torch.load` in `tests/test_training.py` were **remediated** in `f4fcfe9` and `cc41917`. However, `requirements.txt:1` (`torch>=2.6.0`) still permits `torch` `2.6.0`–`2.9.x`, which is vulnerable to **CVE-2026-24747** in the `weights_only` unpickler (fixed in `2.10.0`). **Info Disclosure / DoS:** `chat_app.py:100-102` reads arbitrary `config["text_path"]` from checkpoints; untrusted checkpoints can also supply oversized model dimensions to `make_model(self.config)` (`chat_app.py:103`). |
| **TB-5: Local HTTP Chat Server** (`chat_app.py:136-195`) | HTTP requests to `127.0.0.1:<port>/api/generate` | **DoS / CSRF (LLM10):** Unbounded (and potentially negative) `Content-Length` and prompt size, no `Content-Type: application/json` or `Host` validation (permits cross-site `no-cors` `text/plain` POSTs and DNS rebinding to localhost), missing browser security headers. **XSS (LLM05):** Mitigated (`textContent` used at `chat_app.py:61, 63`). |

### Summary

- **Critical:** 0
- **High:** 0 *(prior High blocker `chat_app.py:94` `weights_only=False` verified fixed in `f4fcfe9`)*
- **Medium:** 2
- **Low:** 2

**Prior Blocker Remediation Verification (`f4fcfe9..f414890`):**
- **`chat_app.py:94` (`f4fcfe9`) — Verified fixed:** Now calls `torch.load(checkpoint_path, map_location="cpu", weights_only=True)`, backed by a regression test in `tests/test_chat_app.py:77-87`. All five `torch.load` call sites across the repository (`chat_app.py:94`, `evaluate.py:24`, `visualize.py:43`, `tests/test_chat_app.py:81`, `tests/test_training.py:284`) now pass `weights_only=True`.
- **`tests/test_training.py:284` (`cc41917`) — Verified fixed:** Passes `weights_only=True` explicitly.
- **`requirements.txt:1` (`8fd72c2`) & `README.md:55-61` (`f414890`) — Partially fixed:** Setting `torch>=2.6.0` closes `CVE-2025-32434` (`torch<=2.5.1`), and `README.md:55-61` warns users about `text_path` loading and untrusted checkpoints. However, PyTorch `2.6.0`–`2.9.x` remains exposed to `CVE-2026-24747` (tracked as a Medium finding below).

**Secrets, Auth & Dependencies Check:**
- **Secrets Handling:** Clean. Zero credentials, API keys, tokens, private keys, or personal host paths found across `git diff main..HEAD`. Local checkpoints (`outputs/checkpoints/cinderella_r*.pt`) remain excluded by `.gitignore`.
- **Authentication & Authorization:** Not applicable to the diff (local CLI training & localhost-only POC; no auth endpoints added). Localhost CSRF/DNS-rebinding/DoS hardening in `chat_app.py` is tracked below.
- **Dependencies & CVEs:** No new packages were added (`data/text_data.py` uses Python stdlib `re`). `numpy` and `matplotlib` have no current direct RCE CVEs affecting this codebase, though both remain unpinned with no lockfile. `torch>=2.6.0` closes `CVE-2025-32434` (`<=2.5.1`) but still permits `2.6.0`–`2.9.x`, which is vulnerable to **CVE-2026-24747** (patched in `2.10.0`).

---

### Findings

#### [MEDIUM] Quadratic Regular Expression Denial of Service (ReDoS) in `CharacterTextDataset.paragraph_starts`

- **Location:** `data/text_data.py:70-74`, `data/text_data.py:86-88` (introduced in `2b77439`, updated in `6437164`)
- **Category:** CWE-1333 (Inefficient Regular Expression Complexity) / OWASP A06 / OWASP LLM10 (Unbounded Consumption)
- **Description:** `paragraph_starts` scans the entire corpus using `re.finditer(r"(?:\A|\n\s*\n)(?=\S)", self.text)`. Because `\s` matches `\n`, the pattern `\n\s*\n` followed by `(?=\S)` has overlapping character classes and backtracks in $O(n^2)$ time on runs of newlines or blank lines not immediately followed by a non-whitespace character. Worse, `sample_batch` (`data/text_data.py:87`) invokes `self.paragraph_starts(max_start + 1)` on every training step (1,200 times in the 20-epoch Cinderella profile where `text_anchor_fraction: 0.25`) without caching or slicing to `length`.
- **Impact:** A user-supplied or untrusted training corpus (`--text-path` or `text_path` in YAML) containing a few kilobytes of consecutive newlines/whitespace stalls CPU training. Empirically measured on `"\n" * n + " "`:
  - `n = 500`: 3.45 ms/call
  - `n = 1,000`: 13.17 ms/call
  - `n = 2,000`: 49.97 ms/call
  - `n = 4,000`: 187.25 ms/call (~3.7 minutes wasted in regex backtracking across 1,200 steps; scales quadratically to hours at ~40 KB).
- **Recommendation:** Replace `\s*` with `[^\S\n]*` (disjoint from `\n`, verified semantically identical across LF, CRLF, multi-blank-line inputs, and `data/cinderella_expanded.txt`, running in guaranteed $O(n)$ time — measured at 0.20 ms for `n = 4,000`), slice to `self.text[:length]`, and cache the computed offsets once per dataset instance:

```python
_PARAGRAPH_START_RE = re.compile(r"(?:\A|\n[^\S\n]*\n)(?=\S)")

def paragraph_starts(self, length: int) -> np.ndarray:
    """Positions below `length` that open the text or follow a blank line."""
    # `[^\S\n]` excludes `\n`, avoiding quadratic backtracking on newline runs.
    starts = [match.end() for match in _PARAGRAPH_START_RE.finditer(self.text[:length])]
    return np.array(starts, dtype=np.int64)
```

---

#### [MEDIUM] Minimum PyTorch Constraint (`torch>=2.6.0`) Still Permits `CVE-2026-24747` in the `weights_only` Unpickler

- **Location:** `requirements.txt:1-3`, `README.md:55-61` (introduced in `8fd72c2`, `f414890`)
- **Category:** OWASP A06:2021 (Vulnerable and Outdated Components) / OWASP LLM03 (Supply Chain) / CWE-502
- **Description:** `requirements.txt:1` constrains `torch>=2.6.0` and `README.md:57-59` states that PyTorch 2.6.0 or newer is sufficient to protect `weights_only=True` checkpoint loading (addressing `CVE-2025-32434` in `<=2.5.1`). However, PyTorch versions prior to `2.10.0` (including `2.6.0` through `2.9.x`) are affected by **CVE-2026-24747** (High, CVSS ~8.8), a memory corruption / arbitrary code execution vulnerability inside PyTorch's `weights_only=True` unpickler itself. In addition, `numpy` and `matplotlib` remain unpinned and no hash-pinned lockfile is committed.
- **Impact:** Users running existing environments on PyTorch `2.6.0`–`2.9.x` satisfy `requirements.txt` and `README.md`'s documented minimum yet remain vulnerable to arbitrary code execution when loading a crafted `.pt` checkpoint via `chat_app.py`, `evaluate.py`, or `visualize.py`. (Fresh installs currently resolve to newer PyTorch releases such as the `2.16.0` runtime used for R0–R3, limiting practical exposure to pre-existing `2.6.x–2.9.x` environments.)
- **Recommendation:** Raise the minimum PyTorch version to `torch>=2.10.0` in `requirements.txt:1` (matching the tested `2.16.0` environment), add minimum floors for `numpy` and `matplotlib`, and update `README.md:57-59` to cite `2.10.0` (covering both `CVE-2025-32434` and `CVE-2026-24747`):

```text
torch>=2.10.0
numpy>=2.0.0
matplotlib>=3.9.0
```

---

#### [LOW] Loose Type Validation for Config Flags (`text_anchor_fraction`, `normalize_local_force`) and Unrestricted `setattr`

- **Location:** `config.py:52`, `config.py:61`, `config.py:72-105`, `data/text_data.py:39-42`, `models/nested_gravity.py:130`
- **Category:** CWE-20 (Improper Input Validation)
- **Description:** `build_config` (`config.py:102-104`) copies YAML values onto `ExperimentConfig` via `hasattr`/`setattr` without checking declared field names or types:
  1. Setting `text_anchor_fraction: true` in YAML produces a Python `bool`. Because `bool` subclasses `int`, `0.0 <= self.anchor_fraction <= 1.0` (`data/text_data.py:41`) silently accepts `True` (anchoring 100% of every batch) instead of rejecting a non-numeric type.
  2. Setting `normalize_local_force: "false"` (quoted) parses via `ast.literal_eval` as the string `"false"`, which evaluates truthy in `if self.normalize_local_force:` (`models/nested_gravity.py:130`), silently enabling normalization.
  3. Pre-existing: `hasattr(config, key)` (`config.py:103`) matches methods like `to_dict`, allowing a YAML file to overwrite `ExperimentConfig` methods instead of restricting keys to `dataclasses.fields(ExperimentConfig)`.
- **Impact:** Silent misconfiguration or `TypeError` crashes when loading untrusted or hand-edited YAML configs.
- **Recommendation:** Reject `bool` in `CharacterTextDataset.__post_init__` and restrict `build_config` to declared dataclass fields with explicit type checks:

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

#### [LOW] Localhost Chat Server Lacks Request Caps, `Content-Type` / `Host` Validation, Security Headers, and Safe Tokenizer Loading

- **Location:** `chat_app.py:100-102`, `chat_app.py:117-119`, `chat_app.py:136-174` (pre-existing on `main`; `chat_app.py` modified in `f4fcfe9` and documented in `README.md:36-62`)
- **Category:** CWE-400 (Uncontrolled Resource Consumption) / CWE-352 (CSRF) / CWE-22 (Path Traversal via Checkpoint Metadata) / OWASP LLM10 (Unbounded Consumption)
- **Description:** Although `chat_app.py` binds exclusively to `127.0.0.1` (`chat_app.py:194`), it retains four defense-in-depth gaps:
  1. `do_POST` (`chat_app.py:154-155`) reads `int(self.headers.get("Content-Length", "0"))` bytes with neither a lower bound (a negative value causes `rfile.read(-1)` to read unboundedly until EOF) nor an upper bound, and imposes no maximum prompt length.
  2. `do_POST` does not verify `Content-Type: application/json` or `Host` / `Origin`. Any website open in the user's browser can send a `no-cors` `POST` with `Content-Type: text/plain` and a JSON body to `http://127.0.0.1:8000/api/generate` without a CORS preflight (triggering CPU-intensive inference), and DNS rebinding can bypass the same-origin policy entirely.
  3. HTTP responses (`chat_app.py:143-147`, `165-169`) omit `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and `X-Frame-Options: DENY`.
  4. `TextGenerator.__init__` (`chat_app.py:100-102`) reads `self.config.text_path` from the checkpoint without restricting paths to the project directory. While `README.md:59-61` now warns users about this, an untrusted checkpoint can still trigger a read of any local UTF-8 file to derive the tokenizer vocabulary (with existence / unique-character count observable via `chat_app.py:110-111` and character membership via `chat_app.py:117-119`).
- **Impact:** Local CPU/memory exhaustion triggered from any open browser tab while `chat_app.py` is running, or local file existence/character-set probing when loading an untrusted checkpoint.
- **Recommendation:** Validate `0 < length <= 16_384` and cap prompt length, require `Content-Type` starting with `application/json`, validate `Host` against `127.0.0.1:<port>` / `localhost:<port>`, add `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and a strict `Content-Security-Policy`, and store `tokenizer.vocab` directly in checkpoints instead of reading `config.text_path` at inference time:

```python
MAX_BODY_BYTES = 16_384

content_type = self.headers.get("Content-Type", "")
if not content_type.lower().startswith("application/json"):
    self._respond(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json."})
    return
length = int(self.headers.get("Content-Length", "0"))
if length <= 0 or length > MAX_BODY_BYTES:
    self._respond(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Invalid or oversized request body."})
    return
```

---

### Positive Observations

- **Unsafe Checkpoint Deserialization Closed Across Entire Repo (`chat_app.py:94`, `evaluate.py:24`, `visualize.py:43`, `tests/test_training.py:284`, `tests/test_chat_app.py:81`):** Every `torch.load` call now explicitly specifies `weights_only=True`, and `tests/test_chat_app.py:77-87` adds a dedicated negative test using a custom `__reduce__` payload to guard against regressions.
- **Cross-Batch Information Leakage Fixed (`models/nested_gravity.py:134-149, 183, 354-357`):** Isolating `center_values` per sequence `(batch_size, num_centers, hidden_dim)` during `forward()` eliminates cross-row state mixing in batched execution (verified by `tests/test_causality.py:55-70`) and restricts buffer write-back strictly to `self.training`, preventing inference-time state mutation across concurrent requests in `ThreadingHTTPServer`.
- **Safe Boundary Validation & Numerical Guardrails (`data/text_data.py:39-42`, `models/nested_gravity.py:130`):** `CharacterTextDataset.__post_init__` explicitly rejects `NaN`, `±inf`, and out-of-range values for `anchor_fraction`; `_combine_local_force` clamps the kernel sum denominator with `.clamp_min(1e-8)`, preventing divide-by-zero / `NaN` propagation.
- **No `eval` / Unsafe YAML Parser (`config.py:72-95`):** Config parsing relies on `ast.literal_eval` over flat `key: value` lines rather than `yaml.load`, avoiding arbitrary object deserialization from YAML configs.
- **Safe Output Rendering (`chat_app.py:61, 63`, `report.py:210-231, 311-315`):** Model completions are rendered via `textContent` (preventing DOM XSS / OWASP LLM05), and `report.py` escapes interpolated values with `html.escape`.
- **Transparent Security & Operational Documentation (`README.md:55-61, 114-119`):** Documentation explicitly informs users about `weights_only=True`, the `text_path` file-read behavior in `chat_app.py`, and the silent fallback to `DEFAULT_TEXT` when `text_path` is missing.
- **Clean Secret Hygiene:** No secrets, tokens, or external network calls were added; `tests/test_chat_app.py` builds ephemeral checkpoints inside `TemporaryDirectory` instead of committing serialized weights.

---

### Recommendations

1. **Current sprint:**
   - Fix the quadratic ReDoS in `data/text_data.py:73` by switching `\n\s*\n` to `\n[^\S\n]*\n`, slicing to `self.text[:length]`, and caching paragraph starts.
   - Raise `requirements.txt:1` from `torch>=2.6.0` to `torch>=2.10.0` (and update `README.md:57-59`) so existing environments are also protected against `CVE-2026-24747`, and add minimum version bounds / a hash-pinned lockfile for `numpy` and `matplotlib`.
   - Strengthen `tests/test_chat_app.py:84-85` from `with contextlib.suppress(pickle.UnpicklingError):` to `with self.assertRaises(pickle.UnpicklingError):` so the test asserts that tampered checkpoints are actively rejected (and use `!r` quoting in `tests/test_chat_app.py:51-52` to match `tests/test_training.py:275-276`).
2. **Next sprint / defense-in-depth:**
   - Harden `config.py:build_config` to validate keys against `dataclasses.fields(ExperimentConfig)` and enforce declared field types (`bool` vs `float`, quoted booleans), and fail fast instead of silently falling back to `DEFAULT_TEXT` when an explicit `text_path` is missing (`data/text_data.py:48-52`).
   - Add body-size caps, `Content-Type: application/json` enforcement, `Host` validation, security headers, and checkpoint-embedded tokenizer vocabularies to `chat_app.py` (or migrate weights to `safetensors` + JSON metadata to eliminate pickle parsing altogether).
   - Add automated CI security checks (`pip-audit` / `osv-scanner` plus `ruff` `S` rules or `bandit`) to catch unsafe deserialization and vulnerable dependency floors continuously.
