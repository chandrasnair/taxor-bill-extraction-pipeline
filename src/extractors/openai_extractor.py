"""GPT-4o / GPT-4o-mini vision extractor (plain REST call, no SDK dependency)."""
import os
import time
import requests

from src.extractors.base import BaseExtractor, EXTRACTION_PROMPT, encode_image_b64, extract_json

# Approximate pricing (USD per 1M tokens). Verify at https://openai.com/api/pricing
PRICES = {
    "gpt-4o":      {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}


class OpenAIExtractor(BaseExtractor):
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.name = model
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set (check your .env file)")

    def _call_api(self, image_path: str):
        b64, mime = encode_image_b64(image_path)
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }],
        }
        start = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        latency = time.time() - start
        if not resp.ok:
            raise RuntimeError(f"{resp.status_code} {resp.reason}: {resp.text[:300]}")
        data = resp.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = usage.get("prompt_tokens", 0)
        out_tok = usage.get("completion_tokens", 0)
        price = PRICES.get(self.model, PRICES["gpt-4o-mini"])
        cost = (in_tok / 1_000_000) * price["input"] + (out_tok / 1_000_000) * price["output"]

        return extract_json(text), cost, latency
