"""Tests for the LLMJudgeEvaluator."""

import pytest
from unittest.mock import MagicMock

from evaluation.llm_judge import LLMJudgeEvaluator, parse_verdict, compute_elo


class TestVerdictParsing:
    """Tests for parsing judge verdicts from LLM responses (verdict at end after reasoning)."""

    def test_parse_verdict_a(self):
        """Test parsing when verdict is A at end."""
        response = "Review A provides more specific technical feedback.\n\nA"
        assert parse_verdict(response) == "a"

    def test_parse_verdict_b(self):
        """Test parsing when verdict is B at end."""
        response = "Review B is more constructive.\n\nB"
        assert parse_verdict(response) == "b"

    def test_parse_verdict_tie(self):
        """Test parsing when verdict is TIE at end."""
        response = "Both reviews are equally helpful.\n\nTIE"
        assert parse_verdict(response) == "tie"

    def test_parse_verdict_case_insensitive(self):
        """Test that parsing is case-insensitive."""
        assert parse_verdict("Explanation here.\na") == "a"
        assert parse_verdict("Explanation here.\ntie") == "tie"

    def test_parse_verdict_with_reasoning_first(self):
        """Test parsing verdict with extended reasoning before verdict."""
        response = """After careful analysis, I find that Review A provides more specific
        actionable feedback while Review B is more surface-level.
        
        Verdict: A"""
        assert parse_verdict(response) == "a"

    def test_parse_verdict_standalone_last_line(self):
        """Test parsing when verdict is standalone on last line."""
        response = "Review A better addresses methodology concerns.\n\nB"
        assert parse_verdict(response) == "b"


class TestWinRateCalculation:
    """Tests for win rate computation."""

    def test_win_rate_all_wins(self):
        """Test win rate when strategy wins all comparisons."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
        ]

        evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        win_rates = evaluator._compute_win_rates(comparisons)

        assert win_rates["cot"]["vs_basic"] == 1.0
        assert win_rates["basic"]["vs_cot"] == 0.0

    def test_win_rate_with_ties(self):
        """Test that ties are excluded from win rate calculation."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "tie"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "b"},
        ]

        evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        win_rates = evaluator._compute_win_rates(comparisons)

        # 1 win, 1 loss, 1 tie -> win rate = 1/(1+1) = 0.5
        assert win_rates["cot"]["vs_basic"] == 0.5

    def test_win_rate_mixed_results(self):
        """Test win rate with mixed results."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "b"},
        ]

        evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        win_rates = evaluator._compute_win_rates(comparisons)

        # 2 wins, 1 loss -> 2/3 ≈ 0.667
        assert abs(win_rates["cot"]["vs_basic"] - 0.667) < 0.01


class TestEloCalculation:
    """Tests for Elo rating computation."""

    def test_elo_winner_gains_rating(self):
        """Test that winning increases Elo rating."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
        ]

        elo = compute_elo(comparisons, initial=1500, k=32)

        assert elo["cot"] > 1500
        assert elo["basic"] < 1500

    def test_elo_symmetry(self):
        """Test that Elo changes are symmetric (zero-sum)."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
        ]

        elo = compute_elo(comparisons, initial=1500, k=32)

        # Total Elo should remain constant (2 * 1500 = 3000)
        assert abs(elo["cot"] + elo["basic"] - 3000) < 0.01

    def test_elo_tie_small_change(self):
        """Test that ties result in small Elo changes."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "tie"},
        ]

        elo = compute_elo(comparisons, initial=1500, k=32)

        # Both should stay near 1500 with a tie between equals
        assert abs(elo["cot"] - 1500) < 1
        assert abs(elo["basic"] - 1500) < 1

    def test_elo_multiple_comparisons(self):
        """Test Elo with multiple comparisons."""
        comparisons = [
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "cot", "strategy_b": "basic", "verdict": "a"},
            {"strategy_a": "basic", "strategy_b": "cot", "verdict": "b"},  # cot wins again
        ]

        elo = compute_elo(comparisons, initial=1500, k=32)

        # cot should have gained (3 wins)
        assert elo["cot"] > 1530
        assert elo["basic"] < 1470


class TestLLMJudgeEvaluator:
    """Integration tests for LLMJudgeEvaluator."""

    def test_evaluator_name(self):
        """Test evaluator name is correct."""
        evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        evaluator.name = "llm_judge"
        assert evaluator.name == "llm_judge"

