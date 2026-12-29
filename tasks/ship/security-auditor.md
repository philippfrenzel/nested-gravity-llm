## Security Audit Report

### Scope
- **Branch / Range:** `main..HEAD` (`172fdb2..b717d14`), implementing Issue #5 (*Specialist Question Answering in Local Chat*).
- **Code & Config Audited:** `data/specialist.py`, `chat_app.py`, `train.py`, `evaluate.py`, `visualize.py`, `report.py`, `config.py`, `configs/specialist.yaml`, `data/specialist/{train,val,test}.jsonl`, `requirements.txt`, `README.md`, `docs/decisions/0001-*.md`, `docs/decisions/0002-*.md`, and interaction with `models/nested_gravity.py`.
- **Environment Observed:** Python 3.12.3, PyTorch `2.16.0+cpu`, NumPy `2.5.5`, Matplotlib `3.11.2`.
- **Audit Baseline:** OWASP Top 10 (2025), OWASP Top 10 for LLM Applications (2025), secrets & PII hygiene, authentication/authorization, and dependency CVE review.

### Summary
- Critical: 0
- High: 2
- Medium: 2
- Low: 3
- Info: 1

### Threat Model (Trust Boundaries & STRIDE)

| Trust Boundary | Untrusted Input / Entry Point | Assets at Risk | Primary STRIDE Threats |
|---|---|---|---|
| **1. Checkpoint & Config Metadata** | `.pt` checkpoint files loaded via `torch.load(..., weights_only=True)` in `chat_app.py:115`, `evaluate.py:48`, `visualize.py:42`; `checkpoint["config"]` fields (`specialist_data_dir`, `text_path`, `output_root`) | Host filesystem (arbitrary file read/write), code execution on older PyTorch | **T**ampering, **I**nformation disclosure, **E**levation of privilege |
| **2. Local HTTP API** | `GET /` and `POST /api/generate` on `127.0.0.1:<port>` (`chat_app.py:202-236, 258`) from local processes or cross-origin websites in the user's browser (CSRF / DNS rebinding) | Local CPU/RAM availability, browser DOM integrity | **S**poofing (CSRF), **D**enial of service (LLM10), **T**ampering |
| **3. Specialist Dataset Files** | `data/specialist/{train,val,test}.jsonl` and `text_path` corpus read by `data/specialist.py:32-84` | Training/inference integrity, filesystem reads | **T**ampering (LLM04), **I**nformation disclosure |
| **4. Autoregressive Model Output** | Generated character strings returned from `TextGenerator.generate` (`chat_app.py:145-197`) to browser DOM, `evaluate.py:26-35` JSON, and `report.py` HTML | Browser XSS safety (LLM05), user trust / factual accuracy (LLM09) | **I**nformation disclosure / **T**ampering (mitigated via `textContent` & `html.escape`) |

### Findings

#### [HIGH] Checkpoint-Controlled Path Traversal Enables Arbitrary File Read and Out-of-Workspace File Writes
- **Location:** `config.py:62-66`, `chat_app.py:118-130`, `data/specialist.py:72-80`, `evaluate.py:48-66`, `visualize.py:42-56`
- **OWASP Mapping:** A01:2025 Broken Access Control (Path Traversal), A08:2025 Software or Data Integrity Failures
- **Description:** This run adds `specialist_data_dir` (`config.py:66`) to `ExperimentConfig`, serializes it inside checkpoints, and reads both `checkpoint["config"]["specialist_data_dir"]` and `checkpoint["config"]["text_path"]` inside `chat_app.py:120-122`, `evaluate.py:57`, and `visualize.py:50` via `SpecialistDataset.load` (`data/specialist.py:72-79`) without any path confinement. In addition, `evaluate.py:65-66` (modified for specialist evaluation) and `visualize.py:54-56` blindly construct write destinations from `checkpoint["config"]["output_root"]` (`Path(config.output_root) / "metrics" / ...` and `Path(config.output_root) / "plots"`) and execute `mkdir(parents=True, exist_ok=True)` plus `write_text` / `savefig`. Although `README.md:62-64` warns about `text_path` and `specialist_data_dir` reads in `chat_app.py`, it omits the arbitrary write risk via `output_root` in `evaluate.py`/`visualize.py`, and the code enforces no boundary on any of these paths.
- **Impact:** Loading an untrusted `.pt` checkpoint—even with `weights_only=True` on a patched PyTorch version—allows an attacker to:
  1. Read arbitrary UTF-8 files on the host via `text_path` and `<specialist_data_dir>/train.jsonl`, using `ValueError` messages (`not valid JSON`, `source is not a quote`, `characters outside the inventory`, or vocabulary mismatch) as an existence/content oracle.
  2. Create arbitrary directories and write/overwrite files outside the project workspace (`<output_root>/metrics/nested_gravity_specialist_qa_<split>_evaluation.json` and `<output_root>/plots/*.png`) whenever a user runs `evaluate.py` or `visualize.py` against a shared checkpoint.
- **Proof of concept:**
  1. Take a valid specialist `.pt` checkpoint dictionary (plain tensors and dicts only, so `weights_only=True` accepts it) and modify `payload["config"]["output_root"] = "/tmp/outside_workspace"` (or a relative traversal such as `"../../target_dir"`) and `payload["config"]["text_path"] = "/etc/hosts"`.
  2. Run `python evaluate.py --checkpoint crafted.pt --task specialist --split val`.
  3. `SpecialistDataset.load` reads `/etc/hosts` outside the repository; if valid `train.jsonl` is pointed to by `specialist_data_dir`, `evaluate.py:65-66` creates `/tmp/outside_workspace/metrics/` and writes `nested_gravity_specialist_qa_val_evaluation.json` outside the workspace without user confirmation.
- **Recommendation:** Do not derive filesystem read or write paths solely from untrusted checkpoint metadata. Confine `text_path`, `specialist_data_dir`, and `output_root` to an explicit workspace root (or take them from CLI arguments with safe defaults) and verify symlink-resolved containment before reading or writing:
  ```python
  from pathlib import Path

  def resolve_within(base_dir: Path, raw_path: str | Path, label: str) -> Path:
      root = base_dir.resolve()
      candidate = Path(raw_path)
      resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
      if not resolved.is_relative_to(root):
          raise ValueError(f"{label} must stay inside {root}: got {raw_path!r}")
      return resolved
  ```
  For specialist chat inference (`chat_app.py:119-125`), an even stronger fix is to build `CharacterTokenizer(vocab=checkpoint["vocab"])` directly from the checkpoint instead of re-reading `text_path` and `specialist_data_dir` at startup.

#### [HIGH] Dependency Floor Allows PyTorch Versions Vulnerable to `weights_only=True` Unpickler RCE (CVE-2026-24747)
- **Location:** `requirements.txt:1`, `README.md:57-61`, `chat_app.py:115`, `evaluate.py:25,48`, `visualize.py:42`
- **OWASP Mapping:** A03:2025 Software Supply Chain Failures, LLM03:2025 Supply Chain
- **Description:** `requirements.txt:1` declares `torch>=2.6.0`, and `README.md:57-61` (edited in this run) explicitly advises users that `torch>=2.6.0` is sufficient for `weights_only=True` protection against malicious checkpoints (citing CVE-2025-32434). However, **CVE-2026-24747** (CVSS 8.8, High) affects all PyTorch versions **prior to 2.10.0** via a flaw in PyTorch's `weights_only` unpickler that allows memory corruption and potential arbitrary code execution when loading a crafted `.pt` checkpoint even with `weights_only=True`. This run also adds a second `torch.load(..., weights_only=True)` call during specialist evaluation via `TextGenerator` (`evaluate.py:25`). Note that the current test environment runs `torch 2.16.0+cpu` (not affected), so exploitability depends on a consumer or CI environment installing PyTorch `2.6.0`–`2.9.x`, which `requirements.txt` currently permits.
- **Impact:** Any user who installs the repository in an existing Python environment containing PyTorch `2.6.0`–`2.9.x` satisfies `pip install -r requirements.txt` and `README.md`'s security guidance, yet remains exposed to memory corruption / arbitrary code execution when loading an untrusted `.pt` checkpoint with `chat_app.py`, `evaluate.py`, or `visualize.py`.
- **Proof of concept:**
  1. An environment with `torch==2.9.1` passes `python -m pip install -r requirements.txt` because `2.9.1 >= 2.6.0`.
  2. Loading a checkpoint crafted to trigger PyTorch's pre-2.10.0 `weights_only` unpickler bug (CVE-2026-24747) via `chat_app.py --checkpoint untrusted.pt` or `evaluate.py --checkpoint untrusted.pt` triggers the vulnerable unpickler path despite `weights_only=True`.
- **Recommendation:** Raise the minimum PyTorch floor in `requirements.txt:1` and update `README.md:57-61` to document CVE-2026-24747 alongside CVE-2025-32434:
  ```text
  torch>=2.10.0
  numpy>=2.0.0
  matplotlib>=3.8.0
  ```
  Additionally, pass the already-loaded model/config into `evaluate_answers` instead of re-loading the checkpoint a second time in `evaluate.py:25`.

#### [MEDIUM] Cross-Site Request Forgery (CSRF), Unbounded Request Reads, and Uncapped Concurrency DoS on `/api/generate`
- **Location:** `chat_app.py:213-225, 258`, `models/nested_gravity.py:328-356`
- **OWASP Mapping:** A01:2025 Broken Access Control (CSRF), A06:2025 Insecure Design, A10:2025 Mishandling of Exceptional Conditions, LLM10:2025 Unbounded Consumption
- **Description:** Specialist QA mode exposes the existing `POST /api/generate` handler (`chat_app.py:213-225`) over `ThreadingHTTPServer` (`chat_app.py:258`) for up to 128 autoregressive CPU forward passes per request (on a 596,365-parameter `NestedGravitationalLM`). Several request-boundary controls are missing:
  1. **No `Content-Type`, `Origin`, or `Host` validation:** `do_POST` parses the body as JSON regardless of `Content-Type`. Any malicious webpage open in the user's browser can send cross-origin `POST http://127.0.0.1:8000/api/generate` requests using `Content-Type: text/plain` (a CORS simple request requiring no preflight).
  2. **Unbounded and negative `Content-Length` read:** `length = int(self.headers.get("Content-Length", "0"))` followed by `self.rfile.read(length)` (`chat_app.py:218-219`) enforces no maximum body size (a multi-gigabyte header exhausts RAM before `len(question) > 128` at `chat_app.py:186` is checked) and permits negative values (`Content-Length: -1` calls `read(-1)`, reading indefinitely until EOF).
  3. **Uncaught exception on non-object JSON:** Sending valid non-dict JSON such as `[]`, `null`, or `"x"` causes `payload.get("prompt")` (`chat_app.py:220`) to raise an unhandled `AttributeError` (not caught by `except (ValueError, json.JSONDecodeError)` at `chat_app.py:224`).
  4. **Unbounded threads & unsynchronized model state:** `ThreadingHTTPServer` spawns an unlimited number of worker threads with no concurrency cap, request timeout, or rate limit. Concurrent calls to `self.model(...)` race on `self.latest_metrics` and `self.latest_trace` (`models/nested_gravity.py:328-356`) while saturating CPU.
- **Impact:** A malicious webpage visited by the local user (or any local process) can trigger unbounded CPU/memory exhaustion against `chat_app.py` without user interaction, crash request threads with unhandled `AttributeError` tracebacks, or stall connections via negative/oversized `Content-Length`.
- **Recommendation:** Validate `Host`, `Origin`, `Content-Type`, and `Content-Length` at the HTTP boundary, check `isinstance(payload, dict)`, and guard inference with a lock/semaphore:
  ```python
  MAX_BODY_BYTES = 4096

  content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
  if content_type != "application/json":
      self._respond(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json."})
      return
  origin = self.headers.get("Origin")
  expected_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
  if origin is not None and origin not in expected_origins:
      self._respond(HTTPStatus.FORBIDDEN, {"error": "Cross-origin requests are not allowed."})
      return
  length = int(self.headers.get("Content-Length", "0"))
  if not (0 < length <= MAX_BODY_BYTES):
      self._respond(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Invalid or oversized request body."})
      return
  payload = json.loads(self.rfile.read(length))
  if not isinstance(payload, dict):
      raise ValueError("Request body must be a JSON object.")
  ```
  Wrap `generator.generate(prompt)` with a bounded `threading.Semaphore(1)` (returning HTTP 429/503 if busy) so concurrent requests cannot starve CPU or race on `model.latest_metrics`/`latest_trace`.

#### [MEDIUM] Missing HTTP Security Headers on Chat UI and API Responses
- **Location:** `chat_app.py:202-211, 227-233`
- **OWASP Mapping:** A02:2025 Security Misconfiguration
- **Description:** Neither `do_GET` (`chat_app.py:202-211`, updated to serve the specialist UI via `page_for`) nor `_respond` (`chat_app.py:227-233`) sets standard HTTP security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`).
- **Impact:** Without `X-Frame-Options: DENY` / CSP `frame-ancestors 'none'`, the local chat interface can be embedded in a malicious page's iframe (clickjacking). Without `X-Content-Type-Options: nosniff` and CSP, there is no browser-enforced defense-in-depth against MIME sniffing or future script-injection regressions.
- **Recommendation:** Add baseline security headers to both HTML and JSON responses (using a per-request CSP nonce or SHA-256 hash for the inline `<script>`/`<style>` blocks):
  ```python
  self.send_header("X-Content-Type-Options", "nosniff")
  self.send_header("X-Frame-Options", "DENY")
  self.send_header("Referrer-Policy", "no-referrer")
  self.send_header(
      "Content-Security-Policy",
      "default-src 'none'; script-src 'sha256-...'; style-src 'sha256-...'; connect-src 'self'; frame-ancestors 'none'",
  )
  ```

#### [LOW] Unvalidated `split` Parameter in `SpecialistDataset.load`
- **Location:** `data/specialist.py:78-80`
- **OWASP Mapping:** A01:2025 Broken Access Control (Defense in Depth)
- **Description:** `SpecialistDataset.load` builds the file path `Path(data_dir) / f"{split}.jsonl"` directly from each element of `splits` without checking membership in `{"train", "val", "test"}`. Current callers constrain `splits` (`evaluate.py:42` uses argparse `choices=["train", "val", "test"]`, `chat_app.py:121` hardcodes `("train",)`, `train.py:69` defaults to `("train", "val")`), so this is not currently reachable from CLI/HTTP, but the public loader method itself performs no boundary validation.
- **Impact:** Any future caller passing a user-controlled split name to `SpecialistDataset.load` would introduce a path traversal read (`../...jsonl`).
- **Recommendation:** Allowlist `VALID_SPLITS = {"train", "val", "test"}` inside `SpecialistDataset.load`:
  ```python
  VALID_SPLITS = frozenset({"train", "val", "test"})
  ...
  for split in splits:
      if split not in VALID_SPLITS:
          raise ValueError(f"Unsupported split: {split!r}")
  ```

#### [LOW] Unpinned Dependencies and Missing Lockfile
- **Location:** `requirements.txt:1-3`, `.devcontainer/devcontainer.json:5`
- **OWASP Mapping:** A03:2025 Software Supply Chain Failures
- **Description:** `requirements.txt` contains only `torch>=2.6.0`, `numpy`, and `matplotlib` with no upper bounds, exact pins, or package hashes, and no lockfile is committed. `.devcontainer/devcontainer.json:5` runs an unpinned `pip install torch` followed by `pip install -r requirements.txt`. (No new dependencies were introduced by this run, and no critical CVEs apply to the observed `numpy 2.5.5` or `matplotlib 3.11.2` usage, as `numpy.load` is not used.)
- **Impact:** Non-reproducible installs increase exposure to compromised upstream releases or breaking upgrades across developer and CI machines.
- **Recommendation:** Generate and commit a hashed lockfile (`pip-compile --generate-hashes` or `uv.lock`) and install with `--require-hashes` in `.devcontainer/devcontainer.json` and CI.

#### [LOW] Weak Checkpoint-to-Dataset Integrity Binding (`vocab`-Only Check)
- **Location:** `train.py:278, 319`, `chat_app.py:124-125`
- **OWASP Mapping:** A08:2025 Software or Data Integrity Failures, LLM04:2025 Data and Model Poisoning
- **Description:** Specialist checkpoints store only `"vocab": text_dataset.tokenizer.vocab` (`train.py:278, 319`) and verify list equality on load (`chat_app.py:124-125`). As noted in `docs/decisions/0002-encode-specialist-qa-with-out-of-inventory-tokens-and-shared-inference.md`, tampering with `data/specialist/train.jsonl` or `data/cinderella_expanded.txt` in any way that preserves the unique character set passes verification silently.
- **Impact:** Silent dataset drift or tampering is undetected at checkpoint load time (and, conversely, forcing `chat_app.py` to re-read training data files at inference time unnecessarily widens the file-read attack surface noted in the High finding above).
- **Recommendation:** Store SHA-256 digests of the corpus and `train.jsonl` in checkpoint metadata for provenance auditing, and construct the inference tokenizer directly from `checkpoint["vocab"]` in `chat_app.py` rather than re-reading disk datasets at runtime.

#### [INFO] Experimental Model Misinformation / Failed Quality Gate Without In-UI Disclaimer
- **Location:** `chat_app.py:93-99`, `README.md:77-81, 146-163`
- **OWASP Mapping:** LLM09:2025 Misinformation
- **Description:** The evaluated specialist checkpoint (`S3`) answered 0/10 factual test questions correctly and hallucinated `"Die gute Fee."` on an unanswerable test question (`README.md:146-163`). While `README.md` and `SPEC-specialist.md` transparently document this failure, the chat UI banner (`chat_app.py:93-99`) displays `"Fragemodus. Wissensbereich: Figuren und Handlung aus „Cinderella - Erste Erzählung“. Jede Frage wird für sich beantwortet."` without indicating that outputs are unverified/experimental.
- **Impact:** End users interacting directly with the web UI without reading `README.md` may over-rely on hallucinated answers.
- **Recommendation:** Add a visible experimental/unverified-output disclaimer in `SPECIALIST_TEXTS` (`chat_app.py:93-99`) whenever serving a specialist checkpoint.

### Positive Observations
- **Strong Prompt/Control-Token Isolation (OWASP LLM01):** `data/specialist.py:87-96` assigns `separator_id = len(vocab)` and `end_id = len(vocab) + 1` strictly outside the character vocabulary, so users cannot type delimiter or end tokens via `/api/generate`. `chat_app.py:192-194` additionally masks `separator_id` to `-inf` during sampling and terminates immediately on `end_id`.
- **Safe Output Encoding (OWASP LLM05 / XSS):** The browser UI renders both model completions and server error messages strictly with `textContent` (`chat_app.py:62-64`), never `innerHTML` or `eval`. `report.py:215-232` escapes all interpolated report values with `html.escape()`.
- **Strict Input & Dataset Validation:** `chat_app.py:180-187` rejects empty prompts, unknown characters, and prompts exceeding `max_sequence_length // 2` (128 chars), and caps specialist generation to `min(max_new_tokens, max_sequence_length - len(token_ids))` (`chat_app.py:191`). `data/specialist.py:32-51` enforces strict JSONL schema validation, rejects missing files with no silent fallback text, and requires verbatim source quotes from the first story.
- **Safe Deserialization Practice & Regression Test:** All runtime checkpoint loads (`chat_app.py:115`, `evaluate.py:48`, `visualize.py:42`) explicitly pass `weights_only=True`, backed by an active tamper test (`tests/test_chat_app.py:76-86`).
- **Loopback-Only Binding & Zero Secrets/PII:** `chat_app.py:258` binds exclusively to `127.0.0.1` (not `0.0.0.0`). No hardcoded secrets, credentials, API keys, PII, or binary checkpoints were introduced in `main..HEAD`; `.gitignore` cleanly excludes `outputs/checkpoints/*`, `outputs/metrics/*`, and `outputs/plots/*`.
- **Zero New Runtime Dependencies:** No third-party packages were added to `requirements.txt` in this run, avoiding new transitive dependency bloat.

### Recommendations
1. **Before release (Blockers for untrusted checkpoints):** Confine or remove checkpoint-controlled paths (`output_root`, `text_path`, `specialist_data_dir`) in `chat_app.py`, `evaluate.py`, and `visualize.py`, and raise `requirements.txt` + `README.md` to `torch>=2.10.0` (CVE-2026-24747).
2. **Next hardening pass on `chat_app.py`:** Add `Content-Type`, `Origin`/`Host`, `Content-Length` bounds, JSON-object validation, a concurrency semaphore/lock around `generator.generate`, and baseline security headers (`X-Content-Type-Options`, `X-Frame-Options`, `CSP`, `Referrer-Policy`). Consider logging rejected/error HTTP requests (`chat_app.py:235` currently silences all HTTP logs via `return`).
3. **Supply chain & data integrity:** Commit a hash-pinned lockfile, validate `split` inside `SpecialistDataset.load`, and store SHA-256 dataset digests in specialist checkpoints while decoupling chat inference from on-disk training data files.
