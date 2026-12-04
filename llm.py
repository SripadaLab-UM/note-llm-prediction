# SPDX-License-Identifier: GPL-3.0-or-later
"""Language-model calls: OpenAI Chat Completions, temperature 0, seed 0. The endpoint and key come from the openai
package's own settings (OPENAI_BASE_URL, OPENAI_API_KEY)."""
import hashlib
import re

_client = None
_refused: dict[str, set[str]] = {}  # settings a model rejected, left out of its later calls


def sha256(prompt: str) -> str:
    """SHA-256 of the exact prompt text, as stored beside each answer."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def chat(model: str, messages: list[dict], effort: str, response_format: dict | None = None) -> str:
    """One call; the reply text. A setting the model rejects (temperature, seed or reasoning effort) is dropped and
    the call repeated."""
    global _client
    from openai import BadRequestError, OpenAI
    if _client is None:
        _client = OpenAI(timeout=240, max_retries=3)
    settings = {"temperature": 0, "seed": 0, "reasoning_effort": effort}
    while True:
        kwargs = {k: v for k, v in settings.items() if k not in _refused.get(model, set())}
        if response_format:
            kwargs["response_format"] = response_format
        try:
            reply = _client.chat.completions.create(model=model, messages=messages, **kwargs)
            return reply.choices[0].message.content or ""
        except BadRequestError as error:
            bad = [k for k in settings if k in str(error).lower() and k not in _refused.get(model, set())]
            if not bad:
                raise
            _refused.setdefault(model, set()).update(bad)


def lab_messages(prompt: str) -> list[dict]:
    """An empty system message and the prompt as the user message, as in Wright et al. 2025."""
    return [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def parse_choice(text: str, options: list[str]) -> str | None:
    """The option a reply names: an exact match after lower-casing and dropping punctuation, otherwise the one option
    found as whole words (the longest of nested options); None if neither."""
    want = {_norm(o): o for o in options}
    reply = _norm(text)
    if reply in want:
        return want[reply]
    hits = [k for k in want if re.search(rf"\b{re.escape(k)}\b", reply)]
    hits = [h for h in hits if not any(h != o and h in o for o in hits)]
    return want[hits[0]] if len(hits) == 1 else None


def parse_number(text: str, lo: int, hi: int) -> int | None:
    """The whole number a reply consists of, if within [lo, hi]."""
    found = re.fullmatch(r"\s*(\d{1,3})(?:\.0+)?\s*\.?\s*", text)
    return int(found.group(1)) if found and lo <= int(found.group(1)) <= hi else None


def ask(model: str, prompt: str, parse, attempts: int, effort: str):
    """parse(reply) for the first reply it accepts, asking up to `attempts` times; None if none is accepted."""
    for _ in range(attempts):
        answer = parse(chat(model, lab_messages(prompt), effort))
        if answer is not None:
            return answer
    return None
