"""Tests for concrete prompting strategies."""

import pytest
from unittest.mock import MagicMock, patch

from inference.zero_shot import ZeroShotStrategy
from inference.zero_shot_role import ZeroShotRoleStrategy
from inference.zero_shot_iclr import ZeroShotICLRStrategy
from inference.few_shot_iclr import FewShotICLRStrategy
from inference.zero_shot_iclr_cot import ZeroShotICLRCoTStrategy


class TestZeroShotStrategy:
    """Tests for ZeroShotStrategy."""

    def test_name(self):
        """Test strategy name is correct."""
        mock_client = MagicMock()
        strategy = ZeroShotStrategy(mock_client)
        assert strategy.name == "zero_shot"

    def test_build_prompt_includes_title(self, sample_paper):
        """Test that prompt includes paper title."""
        mock_client = MagicMock()
        strategy = ZeroShotStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        assert sample_paper.title in prompt

    def test_build_prompt_includes_abstract(self, sample_paper):
        """Test that prompt includes abstract."""
        mock_client = MagicMock()
        strategy = ZeroShotStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        assert sample_paper.abstract in prompt

    def test_build_prompt_includes_content(self, sample_paper):
        """Test that prompt includes paper content."""
        mock_client = MagicMock()
        strategy = ZeroShotStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        assert sample_paper.paper_content in prompt

    def test_generate_review_extracts_rating(self, sample_paper):
        """Test that generate_review extracts rating correctly."""
        from llm.client import CompletionResult

        mock_client = MagicMock()
        mock_client.complete.return_value = CompletionResult(
            content="Good paper. Rating: 7/10",
            total_tokens=100,
            prompt_tokens=80,
            completion_tokens=20,
        )
        mock_client.model = "gpt-4-turbo"
        mock_client.reasoning_effort = None  # Explicitly set to avoid MagicMock

        strategy = ZeroShotStrategy(mock_client)
        review = strategy.generate_review(sample_paper)

        assert review.paper_id == sample_paper.id
        assert review.strategy == "zero_shot"
        assert review.rating == 7
        assert review.tokens_used == 100


class TestZeroShotRoleStrategy:
    """Tests for ZeroShotRoleStrategy."""

    def test_name(self):
        """Test strategy name is correct."""
        mock_client = MagicMock()
        strategy = ZeroShotRoleStrategy(mock_client)
        assert strategy.name == "zero_shot_role"

    def test_prompt_has_role_instructions(self, sample_paper):
        """Test that prompt includes role-based instructions."""
        mock_client = MagicMock()
        strategy = ZeroShotRoleStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        # Should mention being a reviewer
        assert "reviewer" in prompt.lower()


class TestZeroShotICLRStrategy:
    """Tests for ZeroShotICLRStrategy."""

    def test_name(self):
        """Test strategy name is correct."""
        mock_client = MagicMock()
        strategy = ZeroShotICLRStrategy(mock_client)
        assert strategy.name == "zero_shot_iclr"

    def test_prompt_mentions_iclr(self, sample_paper):
        """Test that prompt references ICLR guidelines."""
        mock_client = MagicMock()
        strategy = ZeroShotICLRStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        assert "ICLR" in prompt


class TestFewShotICLRStrategy:
    """Tests for FewShotICLRStrategy."""

    def test_name(self):
        """Test strategy name is correct."""
        mock_client = MagicMock()
        strategy = FewShotICLRStrategy(mock_client)
        assert strategy.name == "few_shot_iclr"

    def test_prompt_has_examples(self, sample_paper):
        """Test that prompt includes example reviews."""
        mock_client = MagicMock()
        strategy = FewShotICLRStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        # Should have example markers
        assert "Example" in prompt or "example" in prompt.lower()


class TestZeroShotICLRCoTStrategy:
    """Tests for ZeroShotICLRCoTStrategy."""

    def test_name(self):
        """Test strategy name is correct."""
        mock_client = MagicMock()
        mock_client.reasoning_effort = None
        strategy = ZeroShotICLRCoTStrategy(mock_client)
        assert strategy.name == "zero_shot_iclr_cot"

    def test_prompt_has_cot_instructions(self, sample_paper):
        """Test that prompt includes chain-of-thought instructions."""
        mock_client = MagicMock()
        mock_client.reasoning_effort = None
        strategy = ZeroShotICLRCoTStrategy(mock_client)
        prompt = strategy.build_prompt(sample_paper)
        # Should mention thinking or reasoning
        assert "think" in prompt.lower() or "reason" in prompt.lower()

    def test_cot_uses_same_client_as_other_strategies(self):
        """Test that CoT uses the same client (no special reasoning handling)."""
        mock_client = MagicMock()
        mock_client.reasoning_effort = None

        cot_strategy = ZeroShotICLRCoTStrategy(mock_client)
        zero_shot_strategy = ZeroShotStrategy(mock_client)

        # Both use the same client
        assert cot_strategy.llm is mock_client
        assert zero_shot_strategy.llm is mock_client


class TestStrategyRegistry:
    """Tests for strategy registry."""

    def test_get_strategy_by_name(self):
        """Test that strategies can be retrieved by name."""
        from inference import get_strategy

        mock_client = MagicMock()
        
        strategy = get_strategy("zero_shot", mock_client)
        assert strategy.name == "zero_shot"
        
        strategy = get_strategy("zero_shot_iclr", mock_client)
        assert strategy.name == "zero_shot_iclr"

    def test_unknown_strategy_raises(self):
        """Test that unknown strategy name raises ValueError."""
        from inference import get_strategy

        mock_client = MagicMock()
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("unknown_strategy", mock_client)

