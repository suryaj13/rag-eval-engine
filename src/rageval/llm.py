"""A small client for any OpenAI-compatible `/chat/completions` endpoint, shared by the LLM judge
and the LLM reader. Standard library only.

What it adds over a bare HTTP call, because each one changes an eval's numbers or its bill:

- a reply that doesn't parse is never turned into a value. It is retried once with the reason,
  then raised as `UnparseableReply`, so the caller decides what a failed reply counts as.
- every parsed reply goes to a JSONL cache keyed on endpoint, model, max_tokens and prompt, so an
  interrupted run resumes without paying twice and an edited prompt never reuses stale replies.
- rate limits, 5xx and dropped connections are retried with backoff (honouring Retry-After);
  a refused key or a bad request fails at once.
- calls, tokens and latency are counted, so a score can be reported next to what it cost.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import statistics
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class EndpointError(RuntimeError):
    """The endpoint refused the request or kept failing."""


class UnparseableReply(ValueError):
    """The model answered, but never in the expected format."""


@dataclass
class Usage:
    calls: int = 0  # successful HTTP calls, including ones whose reply did not parse
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)  # excludes failed tries and backoff

    def cost(self, usd_per_m_in: float, usd_per_m_out: float) -> float:
        total = self.prompt_tokens * usd_per_m_in + self.completion_tokens * usd_per_m_out
        return total / 1e6

    def summary(self, prices: tuple[float, float] | None = None) -> str:
        text = (f"{self.calls} calls, {self.cache_hits} cache hits, {self.prompt_tokens} prompt + "
                f"{self.completion_tokens} completion tokens")
        if self.latencies_ms:
            text += f", p50 {statistics.median(self.latencies_ms):.0f} ms"
        return text + (f", ${self.cost(*prices):.4f}" if prices else "")


def last_json_with(reply: str, key: str) -> dict:
    """The last JSON object in `reply` that has `key`.

    The last one, because reasoning models may draft an object before the final one. Text around
    the objects (prose, code fences) is ignored.
    """
    decoder, found, i = json.JSONDecoder(), None, reply.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(reply, i)
        except json.JSONDecodeError:
            end = i + 1
        else:
            if isinstance(obj, dict) and key in obj:
                found = obj
        i = reply.find("{", end)
    if found is None:
        raise UnparseableReply(f'no JSON object with a "{key}" key')
    return found


class ChatModel:
    """Base for anything that turns a prompt into a parsed value with one model call.

    Subclasses build the prompt and call `self._ask(prompt, parse)`. `cache_field` names the column
    the parsed value is stored under in the cache file.
    """

    cache_field = "value"

    def __init__(self, model: str, base_url: str, api_key: str | None = None,
                 cache: str | Path | None = None, max_tokens: int = 512, timeout_s: float = 60.0,
                 http_retries: int = 4, parse_retries: int = 1,
                 sleep: Callable[[float], None] = time.sleep):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.max_tokens, self.timeout_s = max_tokens, timeout_s
        self.http_retries, self.parse_retries = http_retries, parse_retries
        self.usage = Usage()
        self._sleep = sleep
        self._cache_path = Path(cache) if cache else None
        self._values = self._load_cache()

    def _ask(self, prompt: str, parse: Callable[[str], Any]) -> Any:
        key = self._key(prompt)
        if key in self._values:
            self.usage.cache_hits += 1
            return self._values[key]
        ask = prompt
        for attempt in range(self.parse_retries + 1):
            reply = self._complete(ask)
            try:
                value = parse(reply)
            except UnparseableReply as e:
                if attempt == self.parse_retries:
                    raise UnparseableReply(f"{e}; reply was {reply[:200]!r}") from e
                ask = f"{prompt}\n\nYour last reply was rejected: {e}. Reply with the JSON object."
            else:
                self._store(key, value, reply)
                return value
        raise AssertionError("unreachable")

    def _key(self, prompt: str) -> str:
        """Everything that can change the reply, so editing the prompt invalidates old values."""
        parts = [self.base_url, self.model, self.max_tokens, prompt]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def _load_cache(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if self._cache_path and self._cache_path.exists():
            for line in self._cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    values[row["key"]] = row[self.cache_field]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # a line cut short by a killed run (or another tool's row): redo it
        return values

    def _store(self, key: str, value: Any, reply: str) -> None:
        self._values[key] = value
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            row = json.dumps({"key": key, "model": self.model, self.cache_field: value,
                              "reply": reply})
            # Leading newline: never glue a row onto a line that a killed run left unfinished.
            with self._cache_path.open("a", encoding="utf-8") as f:
                f.write(f"\n{row}")

    def _complete(self, prompt: str) -> str:
        """One chat completion. Retries rate limits, 5xx and dropped connections with backoff."""
        body = json.dumps({
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "rag-eval-engine"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", body, headers)
        for attempt in range(self.http_retries + 1):
            wait = 0.0
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as res:
                    data = json.loads(res.read())
                reply = data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
                if e.code not in (408, 429) and e.code < 500:
                    raise EndpointError(f"{self.model}: {last}") from e
                wait = _retry_after(e.headers.get("Retry-After"))
            except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                tokens = data.get("usage") or {}
                self.usage.calls += 1
                self.usage.prompt_tokens += tokens.get("prompt_tokens") or 0
                self.usage.completion_tokens += tokens.get("completion_tokens") or 0
                self.usage.latencies_ms.append((time.perf_counter() - start) * 1000)
                return reply
            if attempt < self.http_retries:
                self._sleep(max(wait, 2.0**attempt))
        raise EndpointError(f"{self.model}: gave up after {self.http_retries + 1} tries ({last})")


def _retry_after(value: str | None) -> float:
    """Seconds to wait, at most 60. The header may also be a date, which falls back to backoff."""
    return min(float(value), 60.0) if value and value.strip().isdecimal() else 0.0
