"""Print the first Gemini model from the arguments that answers a one-word request.

Listed models are not always callable (retired ones still appear in `models.list`), so the
eval workflow probes its candidates in order and uses the first that works for the key."""

import os
import sys
import time

from google import genai
from google.genai import errors

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def probe(model: str):
    """Reply text, or None. Overload (503) and rate limits (429) are retried: they say nothing
    about whether the model exists; 404 and other client errors move on at once."""
    for attempt in range(5):
        try:
            return client.models.generate_content(model=model, contents="Reply with the word OK.")
        except errors.APIError as exc:
            print(f"{model}: {exc.code} (attempt {attempt + 1})", file=sys.stderr)
            if exc.code not in (429, 500, 503):
                return None
            time.sleep(10 * 2**attempt)
    return None


for model in sys.argv[1:]:
    resp = probe(model)
    if resp is None:
        continue
    if (resp.text or "").strip():
        print(model)
        sys.exit(0)
    print(f"{model}: empty reply", file=sys.stderr)
sys.exit("no candidate model is available for this key")
