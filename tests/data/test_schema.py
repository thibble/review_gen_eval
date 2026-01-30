"""Tests for Pydantic data models."""

import pytest
from pydantic import ValidationError

from data.schema import Paper, Review, GeneratedReview


class TestReviewSchema:
    """Tests for the Review model."""

    def test_valid_review_creation(self, sample_review):
        """Test that a valid review can be created."""
        assert sample_review.recommendation == 8
        assert sample_review.confidence == 4
        assert "recursion" in sample_review.review_text.lower()

    def test_review_with_minimal_fields(self):
        """Test review with only required fields."""
        review = Review(
            reviewer_id=None,
            recommendation=5,
            confidence=None,
            originality=None,
            soundness=None,
            clarity=None,
            review_text="Minimal review.",
        )
        assert review.recommendation == 5
        assert review.reviewer_id is None

    def test_review_recommendation_bounds(self):
        """Test that recommendation must be within valid range."""
        with pytest.raises(ValidationError):
            Review(
                reviewer_id=None,
                recommendation=11,  # Out of range
                confidence=None,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Invalid rating.",
            )

        with pytest.raises(ValidationError):
            Review(
                reviewer_id=None,
                recommendation=0,  # Out of range
                confidence=None,
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Invalid rating.",
            )

    def test_review_confidence_bounds(self):
        """Test that confidence must be within valid range when provided."""
        with pytest.raises(ValidationError):
            Review(
                reviewer_id=None,
                recommendation=5,
                confidence=6,  # Out of range (1-5)
                originality=None,
                soundness=None,
                clarity=None,
                review_text="Invalid confidence.",
            )


class TestPaperSchema:
    """Tests for the Paper model."""

    def test_valid_paper_creation(self, sample_paper):
        """Test that a valid paper can be created."""
        assert sample_paper.id == "304"
        assert sample_paper.decision == "accepted"
        assert len(sample_paper.reviews) == 3

    def test_paper_with_no_reviews(self):
        """Test paper with empty reviews list."""
        paper = Paper(
            id="test",
            title="Test Paper",
            authors=["Author"],
            conference="ICLR 2017",
            decision="rejected",
            abstract="Abstract.",
            paper_content="Content.",
            reviews=[],
            meta_review=None,
        )
        assert paper.reviews == []

    def test_paper_decision_literal(self):
        """Test that decision must be 'accepted' or 'rejected'."""
        with pytest.raises(ValidationError):
            Paper(
                id="test",
                title="Test",
                authors=[],
                conference="ICLR",
                decision="maybe",  # Invalid
                abstract="",
                paper_content="",
                reviews=[],
                meta_review=None,
            )

    def test_paper_to_prompt_vars(self, sample_paper):
        """Test that to_prompt_vars returns correct dict."""
        vars = sample_paper.to_prompt_vars()
        assert vars["title"] == sample_paper.title
        assert vars["abstract"] == sample_paper.abstract
        assert vars["paper_content"] == sample_paper.paper_content

    def test_paper_human_avg_rating(self, sample_paper):
        """Test computation of average human rating."""
        avg = sample_paper.human_avg_rating()
        expected = (8 + 8 + 9) / 3  # 8.33
        assert abs(avg - expected) < 0.01

    def test_paper_human_avg_rating_empty_reviews(self):
        """Test human_avg_rating with no reviews."""
        paper = Paper(
            id="test",
            title="Test",
            authors=[],
            conference="ICLR",
            decision="accepted",
            abstract="",
            paper_content="",
            reviews=[],
            meta_review=None,
        )
        assert paper.human_avg_rating() is None


class TestGeneratedReviewSchema:
    """Tests for the GeneratedReview model."""

    def test_valid_generated_review(self, sample_generated_review):
        """Test that a valid generated review can be created."""
        assert sample_generated_review.paper_id == "304"
        assert sample_generated_review.strategy == "zero_shot_iclr"
        assert sample_generated_review.rating == 7

    def test_generated_review_rating_bounds(self):
        """Test that rating must be within 1-10."""
        with pytest.raises(ValidationError):
            GeneratedReview(
                paper_id="test",
                strategy="test",
                review_text="Test",
                rating=11,  # Out of range
                raw_response="",
                tokens_used=0,
                generation_time_sec=0,
            )

    def test_generated_review_serialization(self, sample_generated_review):
        """Test that generated review can be serialized to dict/JSON."""
        data = sample_generated_review.model_dump()
        assert data["paper_id"] == "304"
        assert data["rating"] == 7
        assert isinstance(data["tokens_used"], int)

