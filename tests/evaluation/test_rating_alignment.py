"""Tests for the RatingAlignmentEvaluator."""

import pytest

from data.schema import GeneratedReview, Paper, Review
from evaluation.rating_alignment import RatingAlignmentEvaluator


class TestExactMatch:
    """Tests for Exact Match calculation."""

    def test_exact_match_when_rating_matches_one_human(self, sample_papers):
        """EM = 1 when generated rating matches at least one human."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304 has ratings [8, 8, 9]. Generate 8 -> matches
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="Good paper",
                    rating=8,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        # Get just the first paper
        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["exact_match_pct"] == 100.0

    def test_exact_match_when_rating_matches_none(self, sample_papers):
        """EM = 0 when generated rating matches no human."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304 has ratings [8, 8, 9]. Generate 5 -> no match
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="Good paper",
                    rating=5,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["exact_match_pct"] == 0.0

    def test_exact_match_aggregation(self, sample_papers):
        """EM aggregation across multiple papers."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304: ratings [8, 8, 9], generate 8 -> match
        # Paper 999: ratings [4, 5], generate 3 -> no match
        # Paper 500: ratings [6, 5], generate 6 -> match
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=8,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                ),
                GeneratedReview(
                    paper_id="999",
                    strategy="test_strategy",
                    review_text="",
                    rating=3,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                ),
                GeneratedReview(
                    paper_id="500",
                    strategy="test_strategy",
                    review_text="",
                    rating=6,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                ),
            ]
        }

        result = evaluator.evaluate(sample_papers, generated)
        # 2 out of 3 match -> 66.67%
        assert abs(result.metrics["test_strategy"]["exact_match_pct"] - 66.67) < 1


class TestMeanAbsoluteError:
    """Tests for MAE calculation."""

    def test_mae_perfect_alignment(self, sample_papers):
        """MAE = 0 when generated rating equals human average."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304: avg = (8+8+9)/3 = 8.33, generate 8 -> MAE ~= 0.33
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=8,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        # Expected: |8 - 8.33| = 0.33
        assert abs(result.metrics["test_strategy"]["mae"] - 0.33) < 0.1

    def test_mae_with_known_error(self, sample_papers):
        """MAE calculation with known error."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304: avg = 8.33. Generate 6 -> MAE = |6 - 8.33| = 2.33
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=6,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert abs(result.metrics["test_strategy"]["mae"] - 2.33) < 0.1


class TestRatingBias:
    """Tests for rating bias calculation."""

    def test_positive_bias_when_too_generous(self, sample_papers):
        """Bias > 0 when generated ratings are higher than human."""
        evaluator = RatingAlignmentEvaluator()

        # Generate ratings 2 higher than human avg
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=10,  # Human avg ~8.33
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["rating_bias"] > 0

    def test_negative_bias_when_too_harsh(self, sample_papers):
        """Bias < 0 when generated ratings are lower than human."""
        evaluator = RatingAlignmentEvaluator()

        # Generate rating lower than human avg
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=4,  # Human avg ~8.33
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["rating_bias"] < 0


class TestDecisionAccuracy:
    """Tests for accept/reject decision accuracy."""

    def test_correct_accept_prediction(self, sample_papers):
        """Accuracy when correctly predicting 'accept'."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304 is accepted. Rate 7 (>= 5.5) -> correct
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=7,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]  # Accepted paper
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["decision_accuracy_pct"] == 100.0

    def test_correct_reject_prediction(self, sample_papers):
        """Accuracy when correctly predicting 'reject'."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 999 is rejected. Rate 4 (< 5.5) -> correct
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="999",
                    strategy="test_strategy",
                    review_text="",
                    rating=4,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[1]]  # Rejected paper
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["decision_accuracy_pct"] == 100.0

    def test_incorrect_prediction(self, sample_papers):
        """Accuracy when prediction is wrong."""
        evaluator = RatingAlignmentEvaluator()

        # Paper 304 is accepted. Rate 4 (< 5.5) -> wrong
        generated = {
            "test_strategy": [
                GeneratedReview(
                    paper_id="304",
                    strategy="test_strategy",
                    review_text="",
                    rating=4,
                    raw_response="",
                    tokens_used=0,
                    generation_time_sec=0,
                )
            ]
        }

        papers = [sample_papers[0]]
        result = evaluator.evaluate(papers, generated)

        assert result.metrics["test_strategy"]["decision_accuracy_pct"] == 0.0


class TestEvaluatorIntegration:
    """Integration tests for the full evaluator."""

    def test_evaluate_returns_correct_structure(
        self, sample_papers, sample_generated_reviews_by_strategy
    ):
        """Test that evaluate() returns properly structured results."""
        evaluator = RatingAlignmentEvaluator()
        result = evaluator.evaluate(sample_papers, sample_generated_reviews_by_strategy)

        assert result.method == "rating_alignment"
        assert "zero_shot" in result.metrics
        assert "zero_shot_iclr" in result.metrics
        assert "exact_match_pct" in result.metrics["zero_shot"]
        assert "mae" in result.metrics["zero_shot"]
        assert "rating_bias" in result.metrics["zero_shot"]
        assert "decision_accuracy_pct" in result.metrics["zero_shot"]

    def test_evaluate_handles_empty_reviews(self, sample_papers):
        """Test evaluator handles case with no generated reviews."""
        evaluator = RatingAlignmentEvaluator()
        result = evaluator.evaluate(sample_papers, {})

        assert result.method == "rating_alignment"
        assert result.metrics == {}

