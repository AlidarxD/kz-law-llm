from __future__ import annotations

import os
import time

from kzlaw.llm.base import LLMResponse


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, api_key: str | None = None) -> None:
        try:
            from google import genai
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'kzlaw[gemini]'") from e
        self._genai = genai
        self.model = model
        self._client = genai.Client(api_key=api_key or os.environ["GOOGLE_API_KEY"])

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        config = self._genai.types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        start = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model, contents=prompt, config=config
        )
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text=resp.text or "",
            model=self.model,
            provider=self.name,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            latency_s=time.perf_counter() - start,
            stop_reason=str(resp.candidates[0].finish_reason) if resp.candidates else None,
            raw=resp,
        )
