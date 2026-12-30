from __future__ import annotations

import argparse
import html
import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from config import ExperimentConfig
from data.specialist import SpecialistDataset
from data.text_data import CharacterTextDataset
from train import make_model


PAGE = """<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Nested Gravity Chat</title>
  <style>
    :root { color-scheme: light; --ink: #16211b; --paper: #f5f0e5; --accent: #006b5e; --line: #bfd0c5; --user: #d7eadb; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; background: repeating-linear-gradient(0deg, var(--paper), var(--paper) 30px, #eee7d8 31px); color: var(--ink); font: 17px Georgia, serif; }
    main { width: min(760px, calc(100% - 32px)); margin: 0 auto; padding: 40px 0 28px; }
    h1 { margin: 0 0 4px; font-size: 30px; font-weight: normal; }
    header p { margin: 0 0 28px; color: #496154; }
    #messages { min-height: 360px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 18px 0; white-space: pre-wrap; }
    .message { margin: 0 0 18px; line-height: 1.5; }
    .label { display: block; margin-bottom: 4px; color: var(--accent); font: 700 12px/1.2 system-ui, sans-serif; letter-spacing: 1px; text-transform: uppercase; }
    .user { padding-left: 14px; border-left: 3px solid var(--user); }
    form { display: grid; grid-template-columns: 1fr auto; gap: 10px; margin-top: 20px; }
    textarea { min-height: 54px; resize: vertical; padding: 12px; border: 1px solid var(--line); border-radius: 4px; background: #fffdf8; color: inherit; font: inherit; }
    button { align-self: end; height: 46px; padding: 0 18px; border: 0; border-radius: 4px; background: var(--accent); color: white; cursor: pointer; font: 700 14px system-ui, sans-serif; }
    button:disabled { opacity: .55; cursor: wait; }
    .error { color: #9b2915; }
    @media (max-width: 540px) { main { width: min(100% - 24px, 760px); padding-top: 24px; } form { grid-template-columns: 1fr; } button { width: 100%; } }
  </style>
</head>
<body>
  <main>
    <header><h1>Nested Gravity Chat</h1><p>Zeichenbasierte Fortsetzung mit dem trainierten Textmodell.</p></header>
    <section id="messages" aria-live="polite"></section>
    <form id="chat-form">
      <textarea id="prompt" aria-label="Nachricht" placeholder="Schreibe einen Anfang ..." required></textarea>
      <button id="send" type="submit">Senden</button>
    </form>
  </main>
  <script>
    const form = document.querySelector('#chat-form');
    const prompt = document.querySelector('#prompt');
    const messages = document.querySelector('#messages');
    const send = document.querySelector('#send');
    function addMessage(label, content, className = '') {
      const item = document.createElement('article');
      item.className = `message ${className}`;
      const heading = document.createElement('span');
      heading.className = 'label';
      heading.textContent = label;
      const text = document.createElement('div');
      text.textContent = content;
      item.append(heading, text);
      messages.append(item);
      item.scrollIntoView({ block: 'end', behavior: 'smooth' });
    }
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const value = prompt.value.trim();
      if (!value) return;
      addMessage('Du', value, 'user');
      prompt.value = '';
      send.disabled = true;
      try {
        const response = await fetch('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: value }) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Die Anfrage ist fehlgeschlagen.');
        addMessage('Modell', data.completion);
      } catch (error) {
        addMessage('Fehler', error.message, 'error');
      } finally {
        send.disabled = false;
        prompt.focus();
      }
    });
  </script>
</body>
</html>"""

# The question mode differs from the continuation page only in these texts.
SPECIALIST_TEXTS = {
    "Zeichenbasierte Fortsetzung mit dem trainierten Textmodell.": (
        "Fragemodus. Wissensbereich: Figuren und Handlung aus „Cinderella - Erste Erzählung“. "
        "Jede Frage wird für sich beantwortet."
    ),
    'aria-label="Nachricht" placeholder="Schreibe einen Anfang ..."': 'aria-label="Frage" placeholder="Stelle eine Frage ..."',
}


def page_for(task: str, story_headings: dict[str, str] | None = None) -> str:
    """The HTML page for a checkpoint of the given task and loaded story scope."""
    page = PAGE
    if task != "specialist":
        return page
    if story_headings and len(story_headings) >= 2:
        titles = " und ".join(f"„{html.escape(title)}“" for title in story_headings.values())
        names = " oder ".join(html.escape(name) for name in story_headings.keys())
        replacements = {
            "Zeichenbasierte Fortsetzung mit dem trainierten Textmodell.": (
                f"Fragemodus. Wissensbereich: Figuren und Handlung aus {titles}. "
                f"Nenne das gewünschte Märchen ({names}) eindeutig in der Frage. "
                "Jede Frage wird für sich beantwortet."
            ),
            'aria-label="Nachricht" placeholder="Schreibe einen Anfang ..."': (
                f'aria-label="Frage" placeholder="Stelle eine Frage zu {names} ..."'
            ),
        }
    else:
        replacements = SPECIALIST_TEXTS
    for old, new in replacements.items():
        page = page.replace(old, new)
    return page


_UNSET: Any = object()
SUPPORTED_CONTEXT_KEYS = frozenset({"allowed_characters", "max_new_tokens"})


@dataclass(frozen=True)
class _GenerationRules:
    allowed_token_ids: frozenset[int] | None = None
    max_new_tokens: int | None = None


class TextGenerator:
    """Loads a text or specialist checkpoint and answers one prompt at a time."""

    def __init__(self, checkpoint_path: Path, temperature: float, max_new_tokens: int, top_k: int = 5) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "config" not in checkpoint or "model_state" not in checkpoint:
            raise ValueError("Checkpoint must contain 'config' and 'model_state'.")
        self.config = ExperimentConfig(**checkpoint["config"])
        if self.config.task == "specialist":
            self.dataset = SpecialistDataset.load(
                self.config.specialist_data_dir, self.config.text_path, ("train",), self.config.seed
            )
            self.tokenizer = self.dataset.tokenizer
            if checkpoint.get("vocab") != self.tokenizer.vocab:
                raise ValueError("The character inventory of the data files does not match the checkpoint.")
        elif self.config.task == "text":
            self.dataset = None
            self.tokenizer = CharacterTextDataset.from_path(
                self.config.text_path, self.config.text_sequence_length, self.config.seed
            ).tokenizer
        else:
            raise ValueError("The chat application requires a checkpoint trained with task='text' or 'specialist'.")
        self.model = make_model(self.config)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k

        vocab_size = self.dataset.vocab_size if self.dataset else len(self.tokenizer.vocab)
        if vocab_size != self.config.vocab_size:
            raise ValueError("Tokenizer vocabulary does not match the checkpoint. Check text_path in its configuration.")

    def _parse_context(self, context: Any) -> _GenerationRules:
        """Validate optional per-request generation rules without mutating generator state."""
        if context is _UNSET:
            return _GenerationRules()
        if not isinstance(context, dict):
            raise ValueError("Context must be a JSON object.")
        if not context:
            raise ValueError("Context must specify at least one supported rule.")
        unknown_keys = sorted(str(key) for key in context if key not in SUPPORTED_CONTEXT_KEYS)
        if unknown_keys:
            raise ValueError(f"Unsupported context keys: {', '.join(unknown_keys)}")

        allowed_token_ids: frozenset[int] | None = None
        if "allowed_characters" in context:
            allowed_characters = context["allowed_characters"]
            if not isinstance(allowed_characters, str) or not allowed_characters:
                raise ValueError("Context 'allowed_characters' must be a non-empty string.")
            unknown_chars = sorted(set(allowed_characters) - set(self.tokenizer.vocab))
            if unknown_chars:
                raise ValueError(
                    f"Context 'allowed_characters' contains unsupported characters: {''.join(unknown_chars)!r}"
                )
            allowed_token_ids = frozenset(self.tokenizer.encode(allowed_characters))

        max_new_tokens: int | None = None
        if "max_new_tokens" in context:
            requested_limit = context["max_new_tokens"]
            if isinstance(requested_limit, bool) or not isinstance(requested_limit, int) or requested_limit <= 0:
                raise ValueError("Context 'max_new_tokens' must be a positive integer.")
            max_new_tokens = requested_limit

        return _GenerationRules(allowed_token_ids=allowed_token_ids, max_new_tokens=max_new_tokens)

    @torch.inference_mode()
    def generate(self, prompt: str, context: Any = _UNSET) -> str:
        """The continuation of a text prompt, or the answer to a specialist question."""
        rules = self._parse_context(context)
        if self.dataset is not None:
            return self._answer(prompt, rules)
        if not prompt:
            raise ValueError("Please enter a prompt.")
        unknown = sorted(set(prompt) - set(self.tokenizer.vocab))
        if unknown:
            raise ValueError(f"Unsupported characters: {''.join(unknown)!r}")

        token_ids = self.tokenizer.encode(prompt)
        generated: list[int] = []
        context_length = max(1, self.config.max_sequence_length)
        limit = self.max_new_tokens if rules.max_new_tokens is None else min(self.max_new_tokens, rules.max_new_tokens)
        if self.config.use_ncm_blocks or getattr(self.model, "use_ncm_blocks", False):
            while len(generated) < limit:
                block_tokens = self._next_block(
                    token_ids[-context_length:],
                    block_size=min(2, limit - len(generated)),
                    allowed=rules.allowed_token_ids,
                )
                token_ids.extend(block_tokens)
                generated.extend(block_tokens)
        else:
            for _ in range(limit):
                next_token = self._next_token(token_ids[-context_length:], allowed=rules.allowed_token_ids)
                token_ids.append(next_token)
                generated.append(next_token)
        return self.tokenizer.decode(generated)

    def _sample_from_logits(
        self,
        raw_logits: torch.Tensor,
        banned: int | None = None,
        allowed: frozenset[int] | None = None,
    ) -> int:
        """Apply temperature, candidate masking before top-k, and multinomial sampling."""
        next_token_logits = raw_logits / self.temperature
        if allowed is not None:
            valid_mask = torch.zeros(next_token_logits.numel(), dtype=torch.bool, device=next_token_logits.device)
            if allowed:
                valid_mask[sorted(allowed)] = True
        else:
            valid_mask = torch.ones(next_token_logits.numel(), dtype=torch.bool, device=next_token_logits.device)
        if banned is not None:
            valid_mask[banned] = False
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            raise ValueError("No allowed candidate tokens remain for generation.")
        next_token_logits = next_token_logits.masked_fill(~valid_mask, float("-inf"))
        top_values, top_indices = torch.topk(next_token_logits, min(self.top_k, valid_count))
        sampled_index = torch.multinomial(torch.softmax(top_values, dim=-1), 1)
        return top_indices[sampled_index].item()

    def _next_token(
        self,
        context: list[int],
        banned: int | None = None,
        allowed: frozenset[int] | None = None,
    ) -> int:
        """Top-k sample after `context`; `banned` is excluded and `allowed` restricts candidates."""
        logits = self.model(torch.tensor([context], dtype=torch.long))
        return self._sample_from_logits(logits[0, -1], banned=banned, allowed=allowed)

    def _next_block(
        self,
        context: list[int],
        block_size: int,
        allowed: frozenset[int] | None = None,
    ) -> list[int]:
        """Top-k sample up to two characters from one NCM block forward pass."""
        block_outputs = self.model.forward_block(torch.tensor([context], dtype=torch.long))
        first_token = self._sample_from_logits(block_outputs["first_logits"][0, -1], allowed=allowed)
        if block_size <= 1:
            return [first_token]
        second_token = self._sample_from_logits(block_outputs["second_logits"][0, -1], allowed=allowed)
        return [first_token, second_token]

    def _answer(self, question: str, rules: _GenerationRules | None = None) -> str:
        """Characters generated after the question up to the end mark or the length limit.

        The question stays in the context as a whole, so it may use at most half
        of max_sequence_length and the answer ends when the context is full.
        """
        if not question:
            raise ValueError("Bitte gib eine Frage ein.")
        unknown = sorted(set(question) - set(self.tokenizer.vocab))
        if unknown:
            raise ValueError(f"Diese Zeichen kennt das Modell nicht: {''.join(unknown)!r}")
        longest = self.config.max_sequence_length // 2
        if len(question) > longest:
            raise ValueError(f"Die Frage ist zu lang (höchstens {longest} Zeichen).")

        active_rules = rules or _GenerationRules()
        limit = (
            self.max_new_tokens
            if active_rules.max_new_tokens is None
            else min(self.max_new_tokens, active_rules.max_new_tokens)
        )
        allowed_ids = (
            None
            if active_rules.allowed_token_ids is None
            else active_rules.allowed_token_ids | {self.dataset.end_id}
        )
        token_ids = self.dataset.encode_question(question)
        generated: list[int] = []
        for _ in range(min(limit, self.config.max_sequence_length - len(token_ids))):
            next_token = self._next_token(token_ids, banned=self.dataset.separator_id, allowed=allowed_ids)
            if next_token == self.dataset.end_id:
                break
            token_ids.append(next_token)
            generated.append(next_token)
        return self.tokenizer.decode(generated)


def make_handler(generator: TextGenerator) -> type[BaseHTTPRequestHandler]:
    class ChatHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            headings = generator.dataset.story_headings if generator.dataset is not None else None
            page = page_for(generator.config.task, headings).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self) -> None:
            if self.path != "/api/generate":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload: Any = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
                prompt = payload.get("prompt")
                if not isinstance(prompt, str):
                    raise ValueError("Prompt must be text.")
                if "context" in payload:
                    completion = generator.generate(prompt, context=payload["context"])
                else:
                    completion = generator.generate(prompt)
                self._respond(HTTPStatus.OK, {"completion": completion})
            except (ValueError, json.JSONDecodeError) as error:
                self._respond(HTTPStatus.BAD_REQUEST, {"error": str(error)})

        def _respond(self, status: HTTPStatus, payload: dict[str, str]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ChatHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a small local interface for a text or specialist checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/nested_gravity_text_char_best.pt"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if args.top_k <= 0:
        raise ValueError("top-k must be greater than zero.")
    generator = TextGenerator(args.checkpoint, args.temperature, args.max_new_tokens, args.top_k)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(generator))
    print(f"Chat available at http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()