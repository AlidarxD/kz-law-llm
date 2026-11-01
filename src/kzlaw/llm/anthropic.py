from __future__ import annotations

import time

from kzlaw.llm.base import LLMResponse


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'kzlaw[anthropic]'") from e
        self.model = model
        # Falls back to the ANTHROPIC_API_KEY environment variable.
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        kwargs = {"system": system} if system else {}
        start = time.perf_counter()
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=time.perf_counter() - start,
            raw=resp,
        )
