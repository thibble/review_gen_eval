"""Tests for LLM client wrapper."""

import pytest
from unittest.mock import MagicMock, patch

from llm.client import LLMClient


class TestLLMClientInit:
    """Tests for LLMClient initialization."""

    @patch.object(LLMClient, "PROVIDERS")
    def test_init_with_openai(self, mock_providers):
        """Test initialization with OpenAI provider."""
        mock_openai_cls = MagicMock()
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_openai_cls

        client = LLMClient(provider="openai", model="gpt-4-turbo", temperature=0.0)
        assert client.provider == "openai"
        assert client.model == "gpt-4-turbo"
        mock_openai_cls.assert_called_once_with(model="gpt-4-turbo", temperature=0.0)

    @patch.object(LLMClient, "PROVIDERS")
    def test_init_with_anthropic(self, mock_providers):
        """Test initialization with Anthropic provider."""
        mock_anthropic_cls = MagicMock()
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_anthropic_cls

        client = LLMClient(provider="anthropic", model="claude-3-5-sonnet-20241022", temperature=0.0)
        assert client.provider == "anthropic"
        mock_anthropic_cls.assert_called_once()

    def test_init_unknown_provider(self):
        """Test that unknown provider raises ValueError."""
        with pytest.raises(ValueError, match="Unknown provider"):
            LLMClient(provider="unknown", model="test")

    @patch.object(LLMClient, "PROVIDERS")
    def test_init_with_reasoning_effort(self, mock_providers):
        """Test that reasoning_effort passes model_kwargs instead of temperature."""
        mock_openai_cls = MagicMock()
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_openai_cls

        client = LLMClient(
            provider="openai", model="gpt-5.1-2025-11-13", reasoning_effort="high"
        )

        assert client.reasoning_effort == "high"
        # Should pass model_kwargs, NOT temperature
        mock_openai_cls.assert_called_once_with(
            model="gpt-5.1-2025-11-13", model_kwargs={"reasoning_effort": "high"}
        )

    @patch.object(LLMClient, "PROVIDERS")
    def test_init_without_reasoning_effort_uses_temperature(self, mock_providers):
        """Test that without reasoning_effort, temperature is used normally."""
        mock_openai_cls = MagicMock()
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_openai_cls

        client = LLMClient(provider="openai", model="gpt-4-turbo", temperature=0.7)

        assert client.reasoning_effort is None
        mock_openai_cls.assert_called_once_with(model="gpt-4-turbo", temperature=0.7)

    @patch.object(LLMClient, "PROVIDERS")
    def test_init_reasoning_effort_low_medium(self, mock_providers):
        """Test reasoning_effort with low and medium values."""
        mock_openai_cls = MagicMock()
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_openai_cls

        for effort in ["low", "medium"]:
            mock_openai_cls.reset_mock()
            client = LLMClient(
                provider="openai", model="gpt-5.1-2025-11-13", reasoning_effort=effort
            )
            assert client.reasoning_effort == effort
            mock_openai_cls.assert_called_once_with(
                model="gpt-5.1-2025-11-13", model_kwargs={"reasoning_effort": effort}
            )


class TestLLMClientComplete:
    """Tests for LLMClient.complete method."""

    @patch.object(LLMClient, "PROVIDERS")
    def test_complete_returns_completion_result(self, mock_providers):
        """Test that complete returns CompletionResult with content and tokens."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Test response"
        mock_response.response_metadata = {
            "token_usage": {
                "total_tokens": 150,
                "prompt_tokens": 100,
                "completion_tokens": 50,
            }
        }
        mock_llm.invoke.return_value = mock_response

        mock_llm_cls = MagicMock(return_value=mock_llm)
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        client = LLMClient(provider="openai", model="gpt-4-turbo")
        result = client.complete("Test prompt")

        assert result.content == "Test response"
        assert result.total_tokens == 150
        assert result.prompt_tokens == 100
        assert result.completion_tokens == 50
        mock_llm.invoke.assert_called_once_with("Test prompt")

    @patch.object(LLMClient, "PROVIDERS")
    def test_complete_handles_missing_token_info(self, mock_providers):
        """Test that complete handles missing token usage gracefully."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Test response"
        mock_response.response_metadata = {}
        mock_llm.invoke.return_value = mock_response

        mock_llm_cls = MagicMock(return_value=mock_llm)
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        client = LLMClient(provider="openai", model="gpt-4-turbo")
        result = client.complete("Test prompt")

        assert result.content == "Test response"
        assert result.total_tokens == 0


class TestLLMClientBatch:
    """Tests for LLMClient.batch method."""

    @patch.object(LLMClient, "PROVIDERS")
    def test_batch_processes_multiple_prompts(self, mock_providers):
        """Test that batch processes multiple prompts."""
        mock_llm = MagicMock()
        mock_responses = [MagicMock(content=f"Response {i}") for i in range(3)]
        mock_llm.batch.return_value = mock_responses

        mock_llm_cls = MagicMock(return_value=mock_llm)
        mock_providers.__contains__ = lambda self, x: x in ["openai", "anthropic"]
        mock_providers.__getitem__ = lambda self, x: mock_llm_cls

        client = LLMClient(provider="openai", model="gpt-4-turbo")
        results = client.batch(["Prompt 1", "Prompt 2", "Prompt 3"])

        assert len(results) == 3
        assert results == ["Response 0", "Response 1", "Response 2"]
