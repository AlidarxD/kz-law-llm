from __future__ import annotations

import inspect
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
        # Falls back to the ANTHROPIC_API_KEY environment variable. The SDK retries rate limits
        # and overload (429/529/5xx) with backoff; a timeout keeps a stalled call from hanging.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=6, timeout=180.0)
        # Recent SDKs/models dropped sampling parameters; pass temperature only if supported.
        params = inspect.signature(self._client.messages.create).parameters
        self._supports_temperature = "temperature" in params

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        kwargs: dict = {"system": system} if system else {}
        if self._supports_temperature:
            kwargs["temperature"] = temperature
        start = time.perf_counter()
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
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
            stop_reason=resp.stop_reason,
            raw=resp,
        )
