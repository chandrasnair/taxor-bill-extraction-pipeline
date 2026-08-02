"""Gemini vision extractor (plain REST call, no SDK dependency)."""
import os
import time
import requests

from src.extractors.base import BaseExtractor, EXTRACTION_PROMPT, encode_image_b64, extract_json

# Approximate pricing (USD per 1M tokens). Verify at https://ai.google.dev/pricing
# before relying on this for a real cost decision - model names get retired
# often (gemini-1.5-flash and then gemini-2.5-flash were both retired in 2026).
# Check https://ai.google.dev/gemini-api/docs/models for the current list
# before submitting if this code has been sitting for a while.
INPUT_PRICE_PER_1M = 0.10    # gemini-3.5-flash-lite input (approx - verify)
OUTPUT_PRICE_PER_1M = 0.40   # gemini-3.5-flash-lite output (approx - verify)


class GeminiExtractor(BaseExtractor):
    def __init__(self, api_key: str = None, model: str = "gemini-3.5-flash-lite"):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.name = model
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not set (check your .env file)")

    def _call_api(self, image_path: str):
        b64, mime = encode_image_b64(image_path)
        # Use the x-goog-api-key header rather than ?key=... in the URL.
        # Newer AI Studio keys (the "AQ." prefix format) are not accepted
        # via the URL query param and return 404s - the header form works
        # for both old (AIzaSy...) and new (AQ....) key formats.
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        payload = {
            "contents": [{
                "parts": [
                    {"text": EXTRACTION_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }],
            "generationConfig": {"temperature": 0.1},
        }
        start = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        latency = time.time() - start
        if not resp.ok:
            raise RuntimeError(f"{resp.status_code} {resp.reason}: {resp.text[:300]}")
        data = resp.json()

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        in_tok = usage.get("promptTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        cost = (in_tok / 1_000_000) * INPUT_PRICE_PER_1M + (out_tok / 1_000_000) * OUTPUT_PRICE_PER_1M

        return extract_json(text), cost, latency
