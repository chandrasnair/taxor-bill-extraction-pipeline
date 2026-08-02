"""Batch-evaluate every extractor individually against a small labeled
ground-truth set, so the README comparison table isn't just vibes.

Usage:
    python -m src.evaluate --ground-truth data/ground_truth.csv --image-dir data/sample_bills
"""
import csv
import time
from pathlib import Path

from src.extractors.gemini_extractor import GeminiExtractor
from src.extractors.openai_extractor import OpenAIExtractor
from src.extractors.claude_extractor import ClaudeExtractor

# Substrings that indicate the model itself is unreachable (billing/quota/auth),
# as opposed to genuinely failing to read a bill correctly. Kept separate so
# the accuracy table doesn't misreport "no credits" as "0% accurate".
UNAVAILABLE_MARKERS = (
    "insufficient_quota", "credit_balance_exhausted", "credit balance is too low",
    "429", "no credits remaining",
)


def _fields_match(pred: dict, truth: dict, field: str, numeric_tolerance: float = 0.01) -> bool:
    p, t = pred.get(field), truth.get(field)
    if p in (None, "") or t in (None, ""):
        return (p in (None, "")) and (t in (None, ""))
    if field == "amount":
        try:
            return abs(float(p) - float(t)) <= numeric_tolerance * max(float(t), 1)
        except (ValueError, TypeError):
            return False
    return str(p).strip().lower() == str(t).strip().lower()


def evaluate(ground_truth_csv: str, image_dir: str, fields=("vendor_name", "amount", "date")):
    """ground_truth_csv columns expected: image_filename, vendor_name, amount, date"""
    rows = list(csv.DictReader(open(ground_truth_csv, encoding="utf-8")))
    extractors = [GeminiExtractor(), OpenAIExtractor(), ClaudeExtractor()]

    summary = {
        e.name: {"correct": {f: 0 for f in fields}, "total": 0, "cost": 0.0,
                  "time": 0.0, "unavailable_count": 0}
        for e in extractors
    }

    for row in rows:
        image_path = str(Path(image_dir) / row["image_filename"])
        for extractor in extractors:
            start = time.time()
            result = extractor.extract(image_path)
            elapsed = time.time() - start

            s = summary[extractor.name]
            s["total"] += 1
            s["cost"] += result.cost_usd
            s["time"] += elapsed

            notes = (result.notes or "").lower()
            if any(marker in notes for marker in UNAVAILABLE_MARKERS):
                s["unavailable_count"] += 1
                continue  # don't count a billing block as a wrong answer

            pred = result.to_dict()
            for f in fields:
                if _fields_match(pred, row, f):
                    s["correct"][f] += 1

    print(f"\n{'Model':<28}{'Field accuracy':<42}{'Avg cost/bill':<16}{'Avg time/bill'}")
    for name, s in summary.items():
        if s["total"] == 0:
            continue
        if s["unavailable_count"] == s["total"]:
            print(f"{name:<28}{'UNAVAILABLE - billing/quota blocked, not evaluated':<42}"
                  f"{'-':<16}{'-'}")
            continue
        scored = s["total"] - s["unavailable_count"]
        acc_str = ", ".join(f"{f}={s['correct'][f] / scored:.0%}" for f in fields) if scored else "n/a"
        avg_cost = s["cost"] / scored if scored else 0
        avg_time = s["time"] / scored if scored else 0
        note = f" ({s['unavailable_count']} unavailable)" if s["unavailable_count"] else ""
        print(f"{name:<28}{acc_str:<42}${avg_cost:<15.4f}{avg_time:.1f}s{note}")

    return summary


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True, help="CSV with image_filename,vendor_name,amount,date")
    parser.add_argument("--image-dir", required=True)
    args = parser.parse_args()
    evaluate(args.ground_truth, args.image_dir)
