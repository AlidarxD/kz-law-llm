from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    stop_reason: str | None = None  # e.g. "end_turn", "max_tokens"
    raw: object | None = field(default=None, repr=False)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface the RAG pipeline needs from an LLM."""

    name: str
    model: str

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse: ...
