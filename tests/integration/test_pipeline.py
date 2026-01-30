"""End-to-end integration tests for the full evaluation pipeline."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm.client import CompletionResult, LLMClient
from main import run_evaluation


def make_completion(content: str) -> CompletionResult:
    """Helper to create a CompletionResult for mocks."""
    return CompletionResult(
        content=content,
        total_tokens=100,
        prompt_tokens=80,
        completion_tokens=20,
    )


@pytest.mark.integration
class TestFullPipeline:
    """Integration tests for the complete evaluation pipeline."""

    def test_pipeline_runs_without_error(self, sample_papers, mock_llm_client):
        """Test that the full pipeline completes without errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 3},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": 0.0,
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": False,
                },
                "evaluation": {
                    "methods": [
                        {"name": "rating_alignment", "enabled": True},
                        {"name": "llm_judge", "enabled": False},
                    ]
                },
                "output": {
                    "dir": tmpdir,
                    "save_reviews": True,
                    "format": "json",
                    "resume": False,
                },
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            # Set up mock LLM
            mock_llm_client.complete.return_value = make_completion(
                "This paper is interesting. Rating: 7/10"
            )
            mock_llm_client.model = "gpt-4-turbo"

            result = run_evaluation(config, papers=sample_papers, llm_client=mock_llm_client)

            assert result is not None
            assert "rating_alignment" in result

    def test_pipeline_saves_outputs(self, sample_papers, mock_llm_client):
        """Test that pipeline saves results to disk."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 1},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": 0.0,
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": False,
                },
                "evaluation": {
                    "methods": [{"name": "rating_alignment", "enabled": True}]
                },
                "output": {
                    "dir": tmpdir,
                    "save_reviews": True,
                    "format": "json",
                    "resume": False,
                },
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            mock_llm_client.complete.return_value = make_completion("Good paper. Rating: 8/10")
            mock_llm_client.model = "gpt-4-turbo"

            run_evaluation(
                config,
                papers=[sample_papers[0]],
                llm_client=mock_llm_client,
                config_path="test_config.yaml",
            )

            # Find the run folder (test_config_TIMESTAMP)
            output_dir = Path(tmpdir)
            run_folders = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("test_config_")]
            assert len(run_folders) == 1
            run_dir = run_folders[0]

            # Check output files exist
            results_files = list((run_dir / "results").glob("*.json"))
            assert len(results_files) >= 1

            # Check reviews were saved
            review_files = list((run_dir / "reviews" / "zero_shot").glob("*.json"))
            assert len(review_files) >= 1

            # Verify review content
            with open(review_files[0]) as f:
                review = json.load(f)
            assert review["rating"] == 8
            assert review["strategy"] == "zero_shot"

    def test_pipeline_multiple_strategies(self, sample_papers, mock_llm_client):
        """Test running with multiple strategies."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 1},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": 0.0,
                },
                "inference": {
                    "strategies": ["zero_shot", "zero_shot_iclr"],
                    "include_human_baseline": False,
                },
                "evaluation": {
                    "methods": [{"name": "rating_alignment", "enabled": True}]
                },
                "output": {
                    "dir": tmpdir,
                    "save_reviews": True,
                    "format": "json",
                    "resume": False,
                },
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            mock_llm_client.complete.return_value = make_completion("Interesting paper. Rating: 7/10")
            mock_llm_client.model = "gpt-4-turbo"

            result = run_evaluation(
                config, papers=[sample_papers[0]], llm_client=mock_llm_client
            )

            # Check both strategies have results
            metrics = result["rating_alignment"]["metrics"]
            assert "zero_shot" in metrics
            assert "zero_shot_iclr" in metrics

    def test_pipeline_rating_alignment_metrics(self, sample_papers, mock_llm_client):
        """Test that rating alignment metrics are computed correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 3},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": 0.0,
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": False,
                },
                "evaluation": {
                    "methods": [{"name": "rating_alignment", "enabled": True}]
                },
                "output": {
                    "dir": tmpdir,
                    "save_reviews": True,
                    "format": "json",
                    "resume": False,
                },
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            # Mock returns rating 8 which matches one of the human ratings for paper 304
            mock_llm_client.complete.return_value = make_completion("Strong paper. Rating: 8/10")
            mock_llm_client.model = "gpt-4-turbo"

            result = run_evaluation(config, papers=sample_papers, llm_client=mock_llm_client)

            metrics = result["rating_alignment"]["metrics"]["zero_shot"]
            assert "exact_match_pct" in metrics
            assert "mae" in metrics
            assert "rating_bias" in metrics
            assert "decision_accuracy_pct" in metrics

            # Paper 304 has ratings [8,8,9], we rate 8 -> exact match
            # Paper 999 has ratings [4,5], we rate 8 -> no match
            # Paper 500 has ratings [6,5], we rate 8 -> no match
            # So 1/3 = 33.33% exact match
            assert metrics["exact_match_pct"] > 30  # At least one match


@pytest.mark.integration
class TestReasoningEffortConfig:
    """Tests for reasoning_effort configuration in pipeline."""

    @patch.object(LLMClient, "PROVIDERS")
    def test_judge_uses_separate_reasoning_effort(self, mock_providers, sample_papers):
        """Test that judge_reasoning_effort is used independently from llm.reasoning_effort."""
        mock_llm_cls = MagicMock()
        mock_llm_instance = MagicMock()
        mock_llm_cls.return_value = mock_llm_instance

        # Alternate between review and judge responses
        responses = iter([
            "Good paper. Rating: 7/10",  # inference
            "A\n\nReview A is better.",  # judge
        ])

        def mock_invoke(prompt):
            response = MagicMock()
            response.content = next(responses, "TIE\n\nBoth are okay.")
            response.response_metadata = {"token_usage": {"total_tokens": 100}}
            return response

        mock_llm_instance.invoke.side_effect = mock_invoke
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 1},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-5.1-2025-11-13",
                    "temperature": 0.0,
                    "reasoning_effort": "low",  # Global: low
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": True,  # Enable for judge comparisons
                },
                "evaluation": {
                    "methods": [
                        {
                            "name": "llm_judge",
                            "enabled": True,
                            "judge_model": "gpt-5.1-2025-11-13",
                            "judge_reasoning_effort": "high",  # Judge: high
                        }
                    ]
                },
                "output": {"dir": tmpdir, "save_reviews": True, "resume": False},
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            run_evaluation(config, papers=[sample_papers[0]])

            # Verify the calls - should have calls with both "low" and "high"
            calls = mock_llm_cls.call_args_list
            assert len(calls) >= 2  # At least inference + judge

            # First call: inference client with reasoning_effort="low"
            inference_call = calls[0]
            assert inference_call.kwargs.get("model_kwargs") == {"reasoning_effort": "low"}

            # Second call: judge client with reasoning_effort="high"
            judge_call = calls[1]
            assert judge_call.kwargs.get("model_kwargs") == {"reasoning_effort": "high"}

    @patch.object(LLMClient, "PROVIDERS")
    def test_judge_falls_back_to_global_reasoning_effort(self, mock_providers, sample_papers):
        """Test judge uses global reasoning_effort when judge_reasoning_effort not set."""
        mock_llm_cls = MagicMock()
        mock_llm_instance = MagicMock()
        mock_llm_cls.return_value = mock_llm_instance

        # Alternate between review and judge responses
        responses = iter([
            "Good paper. Rating: 7/10",  # inference
            "A\n\nReview A is better.",  # judge
        ])

        def mock_invoke(prompt):
            response = MagicMock()
            response.content = next(responses, "TIE\n\nBoth are okay.")
            response.response_metadata = {"token_usage": {"total_tokens": 100}}
            return response

        mock_llm_instance.invoke.side_effect = mock_invoke
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 1},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-5.1-2025-11-13",
                    "temperature": 0.0,
                    "reasoning_effort": "medium",  # Global: medium
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": True,  # Enable human baseline for judge comparisons
                },
                "evaluation": {
                    "methods": [
                        {
                            "name": "llm_judge",
                            "enabled": True,
                            # No judge_reasoning_effort -> should use global
                        }
                    ]
                },
                "output": {"dir": tmpdir, "save_reviews": True, "resume": False},
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            run_evaluation(config, papers=[sample_papers[0]])

            # Both inference and judge calls should use "medium"
            calls = mock_llm_cls.call_args_list
            assert len(calls) >= 2, f"Expected at least 2 calls, got {len(calls)}: {calls}"

            # First call: inference client
            inference_call = calls[0]
            assert inference_call.kwargs.get("model_kwargs") == {
                "reasoning_effort": "medium"
            }, f"Inference call kwargs: {inference_call.kwargs}"

            # Second call: judge client (should fallback to global "medium")
            judge_call = calls[1]
            assert judge_call.kwargs.get("model_kwargs") == {
                "reasoning_effort": "medium"
            }, f"Judge call kwargs: {judge_call.kwargs}"

    @patch.object(LLMClient, "PROVIDERS")
    def test_no_reasoning_effort_uses_temperature(self, mock_providers, sample_papers):
        """Test that without reasoning_effort, temperature is used."""
        mock_llm_cls = MagicMock()
        mock_llm_instance = MagicMock()

        def mock_invoke(prompt):
            response = MagicMock()
            response.content = "Good paper. Rating: 7/10"
            response.response_metadata = {"token_usage": {"total_tokens": 100}}
            return response

        mock_llm_instance.invoke.side_effect = mock_invoke
        mock_llm_cls.return_value = mock_llm_instance
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "data": {"source": "peerread", "max_papers": 1},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": 0.5,
                    # No reasoning_effort
                },
                "inference": {
                    "strategies": ["zero_shot"],
                    "include_human_baseline": False,
                },
                "evaluation": {
                    "methods": [{"name": "rating_alignment", "enabled": True}]
                },
                "output": {"dir": tmpdir, "save_reviews": True, "resume": False},
                "debug": {"enabled": False},
                "parallel": {"enabled": False},
            }

            run_evaluation(config, papers=[sample_papers[0]])

            # Should use temperature, not model_kwargs
            call = mock_llm_cls.call_args_list[0]
            assert call.kwargs.get("temperature") == 0.5
            assert "model_kwargs" not in call.kwargs

