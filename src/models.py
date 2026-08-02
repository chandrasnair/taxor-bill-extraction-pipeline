"""Data models for the bill extraction pipeline."""
from dataclasses import dataclass, asdict
from typing import Optional
import json


@dataclass
class BillData:
    """Structured fields extracted from a bill/receipt image."""
    vendor_name: Optional[str] = None
    amount: Optional[float] = None
    currency: str = "INR"
    date: Optional[str] = None          # ISO format YYYY-MM-DD if determinable
    tax_amount: Optional[float] = None
    tax_rate: Optional[str] = None      # e.g. "18% GST" - kept as free text, rates vary
    bill_number: Optional[str] = None
    category: Optional[str] = None      # best-guess expense category
    confidence: float = 0.0             # model's self-reported confidence 0-1
    notes: Optional[str] = None         # anything the model flagged (illegible, mixed script, etc.)

    # --- metadata added by the pipeline, not the model itself ---
    model_used: Optional[str] = None
    cost_usd: float = 0.0
    latency_s: float = 0.0
    raw_response: Optional[str] = None  # raw JSON text returned, kept for audit/debugging

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2, default=str)

    def is_complete(self) -> bool:
        """Minimal check: do we have what Zoho Books needs to record an expense?"""
        return bool(self.vendor_name and self.amount and self.date)
