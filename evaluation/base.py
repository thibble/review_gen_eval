"""Base classes for evaluation methods."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

from data.schema import GeneratedReview, Paper


@dataclass
class EvaluationResult:
    """Result from an evaluation method."""

    method: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    per_paper_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize result for JSON output."""
        return {
            "method": self.method,
            "timestamp": self.timestamp.isoformat(),
            "config": self.config,
            "metrics": self.metrics,
            "per_paper_results": self.per_paper_results,
        }


class AbstractEvaluator(ABC):
    """Base class for all evaluation methods."""

    name: str

    @abstractmethod
    def evaluate(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> EvaluationResult:
        """Run evaluation and return results.

        Args:
            papers: List of papers with ground truth reviews
            generated_reviews: Dict mapping strategy name to list of generated reviews

        Returns:
            Evaluation results
        """
        pass

