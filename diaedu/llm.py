"""Minimal OpenAI-compatible client for local or explicitly configured remote inference."""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Client(Protocol):
    model: str
    mock: bool
    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion: ...


class OpenAICompatible:
    mock = False

    def __init__(self, base_url: str, model: str, api_key: str = "",
                 temperature: float = 0.2, timeout: float = 120.0):
        if not model:
            raise ValueError("DIAEDU_MODEL is required")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("DIAEDU_BASE_URL must be an HTTP(S) URL")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._key = api_key
        self.temperature = temperature
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> OpenAICompatible:
        return cls(
            os.getenv("DIAEDU_BASE_URL", "http://127.0.0.1:1234/v1"),
            os.environ.get("DIAEDU_MODEL", ""),
            os.environ.get("DIAEDU_API_KEY", ""),
            float(os.getenv("DIAEDU_TEMPERATURE", "0.2")),
            float(os.getenv("DIAEDU_TIMEOUT", "120")),
        )

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        payload = {"model": self.model, "temperature": self.temperature,
                   "max_tokens": max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = "Bearer " + self._key
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as res:
            data = json.loads(res.read())
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Model returned no text")
        usage = data.get("usage") or {}
        return Completion(content.strip(), usage.get("prompt_tokens"),
                          usage.get("completion_tokens"))


class MockClient:
    """Deterministic plumbing test only. Does not generate medical education."""
    model = "offline-mock"
    mock = True

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        if "ROUTER_JSON" in system:
            text = '{"agents": ["nutrition", "activity"], "complexity": "moderate"}'
        else:
            text = "MOCK OUTPUT: no clinical content. A real LLM is required for evaluation."
        return Completion(text, None, None)
