"""Client for the public JSON API behind adilet.zan.kz.

The site is a single-page app; the document page fetches
``GET /api/documents/by-ngr/<ngr>?language=<rus|kaz>``, which returns metadata plus the
full text of the current edition as HTML in ``document.text_content``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from kzlaw.corpus import Language

log = logging.getLogger(__name__)

USER_AGENT = "kzlaw-rag/0.1 (research project; +https://github.com/AlidarXD/kz-law-llm)"


class AdiletError(RuntimeError):
    pass


class AdiletClient:
    def __init__(
        self,
        base_url: str = "https://adilet.zan.kz",
        timeout_s: float = 60.0,
        delay_s: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._client = client or httpx.Client(
            base_url=base_url,
            timeout=timeout_s,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        self._delay_s = delay_s
        self._last_request = 0.0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AdiletClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _throttle(self) -> None:
        wait = self._delay_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def fetch_document(self, ngr: str, language: Language) -> dict[str, Any]:
        self._throttle()
        resp = self._client.get(f"/api/documents/by-ngr/{ngr}", params={"language": language})
        if resp.status_code == 404:
            raise AdiletError(f"{ngr} ({language}) not found on adilet")
        resp.raise_for_status()
        payload = resp.json()
        doc = payload.get("document")
        if not doc or not doc.get("text_content"):
            raise AdiletError(f"{ngr} ({language}): response has no text_content")
        return doc


def raw_path(raw_dir: Path, ngr: str, language: Language) -> Path:
    return raw_dir / f"{ngr}_{language}.json"


def download(
    client: AdiletClient, raw_dir: Path, ngr: str, language: Language, force: bool = False
) -> Path:
    """Download one act in one language and cache it as JSON. Returns the cache path."""
    path = raw_path(raw_dir, ngr, language)
    if path.exists() and not force:
        log.info("cached: %s", path)
        return path
    doc = client.fetch_document(ngr, language)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log.info("downloaded %s (%s): %d chars", ngr, language, len(doc["text_content"]))
    return path
