"""Print the first Gemini model from the arguments that answers a one-word request.

Listed models are not always callable (retired ones still appear in `models.list`), so the
eval workflow probes its candidates in order and uses the first that works for the key."""

import os
import sys

from google import genai
from google.genai import errors

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
for model in sys.argv[1:]:
    try:
        resp = client.models.generate_content(model=model, contents="Reply with the word OK.")
    except errors.APIError as exc:
        print(f"{model}: {exc.code}", file=sys.stderr)
        continue
    if (resp.text or "").strip():
        print(model)
        sys.exit(0)
    print(f"{model}: empty reply", file=sys.stderr)
sys.exit("no candidate model is available for this key")
