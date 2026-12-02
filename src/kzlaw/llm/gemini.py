from __future__ import annotations

import logging
import os
import re
import time

from kzlaw.llm.base import LLMResponse

log = logging.getLogger(__name__)

RETRYABLE = {429, 500, 502, 503, 504}


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Server-suggested delay (`retryDelay: "17s"` in a 429 body) or exponential backoff."""
    match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", str(exc))
    return float(match.group(1)) + 1 if match else min(2**attempt * 2, 60)


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, api_key: str | None = None, max_retries: int = 6) -> None:
        try:
            from google import genai
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'kzlaw[gemini]'") from e
        self._genai = genai
        self.model = model
        self._client = genai.Client(api_key=api_key or os.environ["GOOGLE_API_KEY"])
        self._max_retries = max_retries
        self._sleep = time.sleep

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
        resp = self._call(prompt, config)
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

    def _call(self, prompt: str, config: object) -> object:
        """Rate limits (free tier: a few requests per minute) and transient server errors are
        retried with the delay the API suggests; anything else is raised at once."""
        for attempt in range(self._max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
            except self._genai.errors.APIError as exc:
                if exc.code not in RETRYABLE or attempt == self._max_retries:
                    raise
                delay = _retry_delay(exc, attempt)
                log.warning("Gemini %s, retry %d in %.0fs", exc.code, attempt + 1, delay)
                self._sleep(delay)
        raise AssertionError("unreachable")
