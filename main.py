"""CLI entry point.

Usage:
    python main.py extract path/to/bill.jpg
    python main.py extract path/to/bill.jpg --push-to-zoho
    python main.py batch path/to/folder/
    python main.py batch path/to/folder/ --push-to-zoho
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from src.extractors.gemini_extractor import GeminiExtractor
from src.extractors.openai_extractor import OpenAIExtractor
from src.extractors.claude_extractor import ClaudeExtractor
from src.pipeline import ExtractionPipeline
from src.zoho_books import ZohoBooksClient


def build_pipeline() -> ExtractionPipeline:
    # Cheapest/fastest first; escalate only when the model itself reports low confidence.
    extractors = [
        GeminiExtractor(model="gemini-3.5-flash-lite"),
        OpenAIExtractor(model="gpt-4o-mini"),
        ClaudeExtractor(model="claude-haiku-4-5-20251001"),
    ]
    return ExtractionPipeline(extractors, confidence_threshold=0.75)


def process_one(image_path: str, push: bool = False):
    pipeline = build_pipeline()
    result, trail = pipeline.run(image_path)

    print(f"\n--- {image_path} ---")
    for step in trail:
        flag = "-> escalated" if step.escalated else "-> accepted"
        note_str = f"  ({step.notes})" if step.notes else ""
        print(f"  {step.model_used}: confidence {step.confidence:.2f} {flag}{note_str}")
    print(json.dumps(result.to_dict(), indent=2, default=str))

    if push:
        if not result.is_complete():
            print("!! Missing vendor_name/amount/date - skipping Zoho push. Review manually.")
            return result
        client = ZohoBooksClient()
        response = client.push_expense(result)
        print("Pushed to Zoho Books:", json.dumps(response, indent=2)[:500])

    return result


def process_batch(folder: str, push: bool = False):
    images = [p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    if not images:
        print(f"No images found in {folder}")
        return
    for image_path in images:
        process_one(str(image_path), push=push)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("extract", help="Process a single bill image")
    p1.add_argument("image_path")
    p1.add_argument("--push-to-zoho", action="store_true")

    p2 = sub.add_parser("batch", help="Process every image in a folder")
    p2.add_argument("folder")
    p2.add_argument("--push-to-zoho", action="store_true")

    args = parser.parse_args()

    if args.command == "extract":
        process_one(args.image_path, push=args.push_to_zoho)
    elif args.command == "batch":
        process_batch(args.folder, push=args.push_to_zoho)
