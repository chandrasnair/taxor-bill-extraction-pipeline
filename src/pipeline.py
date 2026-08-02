"""Routing pipeline: try the cheapest model first, escalate to a stronger
(more expensive) model only when confidence is low. This keeps average
cost per bill down without sacrificing accuracy on hard cases."""
from dataclasses import dataclass
from typing import List, Tuple

from src.models import BillData


@dataclass
class RoutingStep:
    model_used: str
    confidence: float
    escalated: bool
    notes: str = None  # carries the failure reason forward if this step errored


class ExtractionPipeline:
    def __init__(self, extractors: list, confidence_threshold: float = 0.75):
        """extractors: ordered list from cheapest/fastest to most capable.
        The pipeline stops at the first extractor whose self-reported
        confidence clears the threshold (or at the last extractor, regardless)."""
        if not extractors:
            raise ValueError("Need at least one extractor")
        self.extractors = extractors
        self.confidence_threshold = confidence_threshold

    def run(self, image_path: str) -> Tuple[BillData, List[RoutingStep]]:
        trail: List[RoutingStep] = []
        best_result = None

        for i, extractor in enumerate(self.extractors):
            result = extractor.extract(image_path)
            is_last = i == len(self.extractors) - 1
            escalated = (not is_last) and result.confidence < self.confidence_threshold
            trail.append(RoutingStep(
                model_used=extractor.name,
                confidence=result.confidence,
                escalated=escalated,
                notes=result.notes,
            ))

            if best_result is None or result.confidence > best_result.confidence:
                best_result = result

            if not escalated:
                break  # confident enough, or this was our last/strongest option

        return best_result, trail
