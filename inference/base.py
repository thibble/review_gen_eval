"""Base classes for prompting strategies."""

import logging
import re
import time
from abc import ABC, abstractmethod

from langchain_core.prompts import ChatPromptTemplate

from data.schema import DebugInfo, GeneratedReview, Paper
from inference.string_joiner import MarkdownJoiner, StringJoiner
from llm.client import LLMClient
from llm.tracer import LLMTracer

logger = logging.getLogger(__name__)


def extract_rating(response: str) -> int:
    """Extract numerical rating from LLM response.

    Searches for patterns like:
    - "Rating: 7/10"
    - "Recommendation: 8/10"
    - "6 out of 10"
    - "Score: 5"
    - Standalone numbers at the end

    Args:
        response: LLM response text

    Returns:
        Rating as integer (1-10)

    Raises:
        ValueError: If no rating can be extracted
    """
    # Try common patterns
    patterns = [
        r"[Rr]ating:\s*(\d+(?:\.\d+)?)\s*/\s*10",
        r"[Rr]ecommendation:\s*(\d+(?:\.\d+)?)\s*/\s*10",
        r"(\d+(?:\.\d+)?)\s*(?:out of|/)\s*10",
        r"[Ss]core:\s*(\d+(?:\.\d+)?)",
        r"\b(\d+(?:\.\d+)?)\s*$",  # Number at end of text
    ]

    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            rating = float(match.group(1))
            rating = round(rating)
            return max(1, min(10, rating))  # Clamp to 1-10

    raise ValueError(f"Could not extract rating from response: {response[:200]}...")


class AbstractPromptStrategy(ABC):
    """Base class for all prompting strategies."""

    name: str
    prompt_template: ChatPromptTemplate

    # Strategies can specify reasoning_effort to use (e.g., "high" for CoT)
    # If set and client doesn't have it, a new client is created with reasoning enabled
    reasoning_effort: str | None = None

    def __init__(
        self,
        llm_client: LLMClient,
        tracer: LLMTracer | None = None,
        joiner_class: type[StringJoiner] = MarkdownJoiner,
    ):
        """Initialize strategy.

        Args:
            llm_client: LLM client for completions
            tracer: Optional tracer for debugging
            joiner_class: StringJoiner subclass for formatting prompt sections
        """
        # If strategy wants reasoning and client doesn't have it, create one
        if self.reasoning_effort and not llm_client.reasoning_effort:
            logger.info(
                f"Strategy '{self.name}' enabling reasoning_effort={self.reasoning_effort}"
            )
            self.llm = llm_client.with_reasoning(self.reasoning_effort)
        else:
            self.llm = llm_client

        self.tracer = tracer
        self.joiner_class = joiner_class

    @abstractmethod
    def build_prompt(self, paper: Paper) -> str:
        """Construct the prompt for this strategy.

        Args:
            paper: Paper to review

        Returns:
            Formatted prompt string
        """
        pass

    def generate_review(
        self, paper: Paper, include_prompt_in_debug: bool = False, run_id: str | None = None
    ) -> GeneratedReview:
        """Generate a review for the given paper.

        Args:
            paper: Paper to review
            include_prompt_in_debug: Whether to include full prompt in debug info
            run_id: Optional run identifier for grouping traces

        Returns:
            Generated review with extracted rating
        """
        prompt = self.build_prompt(paper)

        # Metadata for Langfuse tracing (langfuse_* keys have special meaning)
        metadata = {
            # Langfuse special keys
            "langfuse_session_id": run_id,  # Groups all traces in this run
            "langfuse_tags": [self.name, paper.conference, paper.decision],
            # Custom metadata (appears in trace details)
            "paper_id": paper.id,
            "paper_title": paper.title[:100],  # Truncate for readability
            "conference": paper.conference,
            "decision": paper.decision,
            "strategy": self.name,
            "num_human_reviews": len(paper.reviews),
            "human_avg_rating": round(sum(r.recommendation for r in paper.reviews) / len(paper.reviews), 2)
            if paper.reviews
            else None,
        }

        start = time.time()
        result = self.llm.complete(prompt, metadata=metadata)
        latency_ms = (time.time() - start) * 1000

        # Log trace if enabled
        if self.tracer:
            self.tracer.log(
                strategy=self.name,
                paper_id=paper.id,
                model=self.llm.model,
                prompt=prompt,
                response=result.content,
                tokens={
                    "total": result.total_tokens,
                    "prompt": result.prompt_tokens,
                    "completion": result.completion_tokens,
                },
                latency_ms=latency_ms,
            )

        rating = extract_rating(result.content)

        # Build debug info (always include model/reasoning, optionally prompt)
        debug = DebugInfo(
            model=self.llm.model,
            reasoning_effort=self.llm.reasoning_effort,
            prompt=prompt if include_prompt_in_debug else None,
        )

        return GeneratedReview(
            paper_id=paper.id,
            strategy=self.name,
            rating=rating,
            tokens_used=result.total_tokens,
            generation_time_sec=latency_ms / 1000,
            debug=debug,
            review_text=result.content,
        )

