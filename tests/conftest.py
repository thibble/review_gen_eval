"""Shared fixtures for all tests."""

import pytest
from unittest.mock import MagicMock

from data.schema import Paper, Review, GeneratedReview


@pytest.fixture
def sample_review() -> Review:
    """A single human review from PeerRead."""
    return Review(
        reviewer_id="reviewer_1",
        recommendation=8,
        confidence=4,
        originality=4,
        soundness=None,
        clarity=None,
        review_text=(
            "This paper argues that being able to handle recursion is very "
            "important for neural programming architectures. The authors show "
            "how to verify correctness by evaluating the learned program on "
            "only a small set of base cases."
        ),
    )


@pytest.fixture
def sample_paper(sample_review) -> Paper:
    """A complete paper with multiple reviews."""
    return Paper(
        id="304",
        title="Making Neural Programming Architectures Generalize via Recursion",
        authors=["Jonathon Cai", "Richard Shin", "Dawn Song"],
        conference="ICLR 2017",
        decision="accepted",
        abstract=(
            "Empirically, neural networks that attempt to learn programs from "
            "data have exhibited poor generalizability. In order to address "
            "these issues, we propose augmenting neural architectures with a "
            "key abstraction: recursion."
        ),
        paper_content="Full paper content goes here...",
        reviews=[
            sample_review,
            Review(
                reviewer_id="reviewer_2",
                recommendation=8,
                confidence=3,
                originality=None,
                soundness=None,
                clarity=None,
                review_text=(
                    "This is a very interesting and fairly easy to read paper. "
                    "The authors present a small, yet nifty approach."
                ),
            ),
            Review(
                reviewer_id="reviewer_3",
                recommendation=9,
                confidence=5,
                originality=2,
                soundness=2,
                clarity=3,
                review_text=(
                    "This paper improves significantly upon the original NPI work, "
                    "showing that the model generalizes far better."
                ),
            ),
        ],
        meta_review="The reviewers were very favourable.",
    )


@pytest.fixture
def sample_papers(sample_paper) -> list[Paper]:
    """A small list of papers for batch testing."""
    accepted_paper = sample_paper

    rejected_paper = Paper(
        id="999",
        title="A Less Convincing Approach",
        authors=["Test Author"],
        conference="ICLR 2017",
        decision="rejected",
        abstract="This paper proposes something not very novel.",
        paper_content="Content of rejected paper...",
        reviews=[
            Review(
                reviewer_id="r1",
                recommendation=4,
                confidence=4,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="The novelty is limited.",
            ),
            Review(
                reviewer_id="r2",
                recommendation=5,
                confidence=3,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Missing important baselines.",
            ),
        ],
        meta_review=None,
    )

    borderline_paper = Paper(
        id="500",
        title="A Borderline Submission",
        authors=["Another Author"],
        conference="ICLR 2017",
        decision="accepted",
        abstract="This paper is okay.",
        paper_content="Content of borderline paper...",
        reviews=[
            Review(
                reviewer_id="r1",
                recommendation=6,
                confidence=3,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Interesting but incremental.",
            ),
            Review(
                reviewer_id="r2",
                recommendation=5,
                confidence=4,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Needs more experiments.",
            ),
        ],
        meta_review=None,
    )

    return [accepted_paper, rejected_paper, borderline_paper]


@pytest.fixture
def sample_generated_review() -> GeneratedReview:
    """A generated review from one of our prompting strategies."""
    return GeneratedReview(
        paper_id="304",
        strategy="zero_shot_iclr",
        review_text=(
            "This paper presents a novel approach to neural programming by "
            "incorporating recursion. Strengths: The key insight is valuable. "
            "Weaknesses: Limited evaluation on complex tasks. "
            "Recommendation: 7/10"
        ),
        rating=7,
        raw_response="<thinking>...</thinking>\n\nThis paper presents...",
        tokens_used=1250,
        generation_time_sec=3.5,
    )


@pytest.fixture
def sample_generated_reviews_by_strategy(sample_papers) -> dict[str, list[GeneratedReview]]:
    """Generated reviews for multiple strategies across multiple papers."""
    strategies = ["zero_shot", "zero_shot_iclr"]

    # Simulate different rating patterns per strategy
    rating_adjustments = {
        "zero_shot": 2,  # +2 bias (too generous)
        "zero_shot_iclr": 0,  # no bias (well calibrated)
    }

    result = {s: [] for s in strategies}

    for paper in sample_papers:
        human_avg = sum(r.recommendation for r in paper.reviews) / len(paper.reviews)

        for strategy in strategies:
            adj = rating_adjustments[strategy]
            rating = min(10, max(1, round(human_avg + adj)))

            result[strategy].append(
                GeneratedReview(
                    paper_id=paper.id,
                    strategy=strategy,
                    review_text=f"Generated review for {paper.id}. Rating: {rating}/10",
                    rating=rating,
                    raw_response="...",
                    tokens_used=1000,
                    generation_time_sec=2.0,
                )
            )

    return result


@pytest.fixture
def mock_llm_client():
    """Mock LLM client that returns predictable responses."""
    from llm.client import CompletionResult

    client = MagicMock()
    client.complete.return_value = CompletionResult(
        content=(
            "This paper presents interesting ideas. "
            "Strengths: Novel approach. "
            "Weaknesses: Limited experiments. "
            "Rating: 6/10"
        ),
        total_tokens=500,
        prompt_tokens=400,
        completion_tokens=100,
    )
    client.model = "gpt-4-turbo"
    client.reasoning_effort = None  # Explicit to avoid MagicMock leaking into DebugInfo
    return client


@pytest.fixture
def mock_llm_judge():
    """Mock LLM client specifically for judging tasks."""
    from llm.client import CompletionResult

    client = MagicMock()
    verdicts = iter(["A", "B", "TIE", "A", "B"])

    def mock_complete(prompt, **kwargs):
        try:
            verdict = next(verdicts)
        except StopIteration:
            verdict = "TIE"
        return CompletionResult(
            content=f"{verdict}\n\nReview {verdict} provides more specific feedback.",
            total_tokens=100,
            prompt_tokens=80,
            completion_tokens=20,
        )

    client.complete.side_effect = mock_complete
    return client


@pytest.fixture
def test_config() -> dict:
    """Minimal configuration for testing."""
    return {
        "data": {
            "source": "peerread",
            "split": "test",
            "max_papers": 10,
            "conferences": ["ICLR 2017"],
        },
        "llm": {
            "provider": "openai",
            "model": "gpt-4-turbo",
            "temperature": 0.0,
            "max_tokens": 2048,
        },
        "inference": {
            "strategies": ["zero_shot", "zero_shot_iclr"],
            "include_human_baseline": True,
        },
        "evaluation": {
            "methods": [
                {"name": "rating_alignment", "enabled": True},
                {"name": "llm_judge", "enabled": False},
            ]
        },
        "output": {"dir": "./test_outputs", "save_reviews": False, "format": "json"},
    }

