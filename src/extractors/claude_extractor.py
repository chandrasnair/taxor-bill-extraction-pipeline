"""Claude vision extractor (plain REST call, no SDK dependency)."""
import os
import time
import requests

from src.extractors.base import BaseExtractor, EXTRACTION_PROMPT, encode_image_b64, extract_json

# Approximate pricing (USD per 1M tokens). Verify at https://www.anthropic.com/pricing
# Model names get retired periodically - check https://platform.claude.com/docs/en/about-claude/models/overview
# before submitting if this has been sitting for a while.
PRICES = {
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-5":           {"input": 3.00, "output": 15.00},
}


class ClaudeExtractor(BaseExtractor):
    def __init__(self, api_key: str = None, model: str = "claude-haiku-4-5-20251001"):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.name = model
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not set (check your .env file)")

    def _call_api(self, image_path: str):
        b64, mime = encode_image_b64(image_path)
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": 0.1,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }],
        }
        start = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        latency = time.time() - start
        if not resp.ok:
            raise RuntimeError(f"{resp.status_code} {resp.reason}: {resp.text[:300]}")
        data = resp.json()

        text = data["content"][0]["text"]
        usage = data.get("usage", {})
        in_tok = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        price = PRICES.get(self.model, PRICES["claude-haiku-4-5-20251001"])
        cost = (in_tok / 1_000_000) * price["input"] + (out_tok / 1_000_000) * price["output"]

        return extract_json(text), cost, latency
