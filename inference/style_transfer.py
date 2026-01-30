"""Style transfer for human reviews to match generated review style."""

import logging
import random
import time

from data.schema import DebugInfo, GeneratedReview, Paper
from llm.client import LLMClient

logger = logging.getLogger(__name__)

STYLE_TRANSFER_PROMPT = """Rewrite the human review below to match the writing style of the example reviews.
Keep the content, key points, and assessment as-is. Only change the writing style (tone, structure, vocabulary, formatting).

## Paper Title
{title}

## Example Review 1 (style reference)
{example_1}

## Example Review 2 (style reference)
{example_2}

## Human Review (content to preserve)
{human_review}

## Rewritten Review:"""


def rewrite_human_review(
    llm_client: LLMClient,
    paper: Paper,
    human_review_text: str,
    human_rating: int,
    example_reviews: list[str],
    run_id: str | None = None,
) -> GeneratedReview:
    """Rewrite a human review to match the style of generated reviews.

    Args:
        llm_client: LLM client for completions
        paper: Paper being reviewed
        human_review_text: Original human review text
        human_rating: Original human rating (preserved)
        example_reviews: 2 example reviews to use as style reference
        run_id: Optional run ID for tracing

    Returns:
        GeneratedReview with strategy="human_styled"
    """
    if len(example_reviews) < 2:
        raise ValueError("Need at least 2 example reviews for style transfer")

    prompt = STYLE_TRANSFER_PROMPT.format(
        title=paper.title,
        example_1=example_reviews[0],
        example_2=example_reviews[1],
        human_review=human_review_text,
    )

    metadata = {
        "langfuse_session_id": run_id,
        "langfuse_tags": ["style_transfer", paper.conference],
        "paper_id": paper.id,
        "task_type": "style_transfer",
    }

    start = time.time()
    result = llm_client.complete(prompt, metadata=metadata)
    latency_sec = time.time() - start

    return GeneratedReview(
        paper_id=paper.id,
        strategy="human_styled",
        rating=human_rating,  # Preserve original human rating
        tokens_used=result.total_tokens,
        generation_time_sec=latency_sec,
        debug=DebugInfo(model=llm_client.model, prompt=prompt),
        review_text=result.content,
    )


def get_style_exemplars(
    generated_reviews: dict[str, list[GeneratedReview]],
    n_exemplars: int = 2,
) -> list[str]:
    """Get random review texts to use as style exemplars.

    Args:
        generated_reviews: Dict of strategy -> list of reviews
        n_exemplars: Number of exemplars to return

    Returns:
        List of review texts
    """
    # Collect all generated review texts
    all_reviews = []
    for reviews in generated_reviews.values():
        all_reviews.extend([r.review_text for r in reviews])

    if len(all_reviews) < n_exemplars:
        raise ValueError(f"Need at least {n_exemplars} generated reviews for style transfer")

    return random.sample(all_reviews, n_exemplars)
