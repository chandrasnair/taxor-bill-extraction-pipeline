"""Shared logic for all vision-LLM bill extractors."""
import base64
import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple

from src.models import BillData

EXTRACTION_PROMPT = """You are reading a photo of a handwritten or printed Indian bill/receipt.
The text may be in English, Hindi, Malayalam, or a mix of scripts, and handwriting may be messy.

Extract the following fields and return ONLY a single JSON object, no markdown fences, no commentary:

{
  "vendor_name": string or null,
  "amount": number or null,          // total amount paid, as a plain number, no currency symbol
  "currency": string,                 // ISO code, default "INR" if unclear
  "date": string or null,             // format YYYY-MM-DD if you can determine it, else your best guess string
  "tax_amount": number or null,       // GST/tax amount if shown separately, else null
  "tax_rate": string or null,         // e.g. "18% GST", null if not shown
  "bill_number": string or null,
  "category": string or null,         // best guess: e.g. "transport", "food", "stationery", "medical"
  "confidence": number,               // your own confidence in this extraction, 0.0 to 1.0
  "notes": string or null             // flag anything uncertain: illegible text, mixed script, guessed values, etc.
}

If a field is genuinely not visible or not determinable, use null rather than guessing wildly.
Be honest in "confidence" - a messy handwritten bill should score lower than a clear printed one.
"""


def encode_image_b64(image_path: str) -> Tuple[str, str]:
    """Return (base64_data, mime_type) for an image file."""
    path = Path(image_path)
    ext = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
    }.get(ext, "image/jpeg")
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return data, mime


def extract_json(text: str) -> dict:
    """Vision models sometimes wrap JSON in markdown fences or add stray text.
    Pull out the first {...} block and parse it."""
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text.strip())
    text = re.sub(r"```$", "", text.strip())
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model response: {text[:200]}")
    return json.loads(match.group(0))


class BaseExtractor(ABC):
    name: str = "base"

    @abstractmethod
    def _call_api(self, image_path: str) -> Tuple[dict, float, float]:
        """Return (parsed_json_dict, cost_usd, latency_s). Implemented per provider."""
        raise NotImplementedError

    def extract(self, image_path: str) -> BillData:
        start = time.time()
        try:
            parsed, cost, latency = self._call_api(image_path)
        except Exception as e:
            # Never let one provider's failure crash the whole pipeline -
            # return a zero-confidence result so the router escalates instead.
            return BillData(
                model_used=self.name,
                confidence=0.0,
                notes=f"extraction failed: {e}",
                latency_s=time.time() - start,
            )
        bill = BillData(
            vendor_name=parsed.get("vendor_name"),
            amount=parsed.get("amount"),
            currency=parsed.get("currency") or "INR",
            date=parsed.get("date"),
            tax_amount=parsed.get("tax_amount"),
            tax_rate=parsed.get("tax_rate"),
            bill_number=parsed.get("bill_number"),
            category=parsed.get("category"),
            confidence=float(parsed.get("confidence") or 0.0),
            notes=parsed.get("notes"),
            model_used=self.name,
            cost_usd=cost,
            latency_s=latency,
            raw_response=json.dumps(parsed),
        )
        return bill
