"""Tests for inference base classes and utilities."""

import pytest
from unittest.mock import MagicMock

from inference.base import AbstractPromptStrategy, extract_rating


class TestExtractRating:
    """Tests for rating extraction from LLM responses."""

    def test_extract_rating_standard_format(self):
        """Test extraction from 'Rating: X/10' format."""
        response = "This paper is good. Rating: 7/10"
        assert extract_rating(response) == 7

    def test_extract_rating_recommendation_format(self):
        """Test extraction from 'Recommendation: X/10' format."""
        response = "Recommendation: 8/10\n\nThis paper presents..."
        assert extract_rating(response) == 8

    def test_extract_rating_out_of_ten(self):
        """Test extraction from 'X out of 10' format."""
        response = "I give this paper a 6 out of 10."
        assert extract_rating(response) == 6

    def test_extract_rating_score_format(self):
        """Test extraction from 'Score: X' format."""
        response = "Final score: 5. The paper needs more work."
        assert extract_rating(response) == 5

    def test_extract_rating_from_end(self):
        """Test extraction when rating is at the end."""
        response = "Good paper overall. 8"
        assert extract_rating(response) == 8

    def test_extract_rating_clamps_to_range(self):
        """Test that ratings outside 1-10 are clamped."""
        response = "Rating: 15/10"  # Too high
        assert extract_rating(response) == 10

        response = "Rating: 0/10"  # Too low
        assert extract_rating(response) == 1

    def test_extract_rating_missing_raises(self):
        """Test that missing rating raises ValueError."""
        response = "This paper is interesting but has issues."
        with pytest.raises(ValueError, match="Could not extract rating"):
            extract_rating(response)

    def test_extract_rating_handles_decimals(self):
        """Test that decimal ratings are rounded."""
        response = "Rating: 7.5/10"
        assert extract_rating(response) == 8


class TestAbstractPromptStrategy:
    """Tests for AbstractPromptStrategy interface."""

    def test_strategy_has_required_methods(self):
        """Test that abstract strategy defines required methods."""
        # Check abstract methods exist
        assert hasattr(AbstractPromptStrategy, "generate_review")
        assert hasattr(AbstractPromptStrategy, "build_prompt")

    def test_concrete_strategies_have_name(self):
        """Test that concrete strategies define name attribute."""
        from inference import STRATEGIES

        for name, strategy_cls in STRATEGIES.items():
            assert hasattr(strategy_cls, "name")
            assert strategy_cls.name == name

