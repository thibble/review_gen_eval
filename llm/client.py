"""Unified LLM client using LangChain for provider-agnostic access."""

from dataclasses import dataclass
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


@dataclass
class CompletionResult:
    """Result from an LLM completion with metadata."""

    content: str
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int


class LLMClient:
    """Wrapper for LangChain chat models with structured output support."""

    PROVIDERS = {
        "openai": ChatOpenAI,
        "anthropic": ChatAnthropic,
    }

    def __init__(
        self,
        provider: str,
        model: str,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        callbacks: list[Any] | None = None,
    ):
        """Initialize LLM client.

        Args:
            provider: LLM provider ("openai" or "anthropic")
            model: Model identifier (e.g., "gpt-5.1-2025-11-13")
            temperature: Sampling temperature (0.0 for deterministic)
            reasoning_effort: For reasoning models: "low", "medium", or "high"
            callbacks: Optional list of LangChain callbacks (e.g., Langfuse handler)
        """
        if provider not in self.PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}. Choose from {list(self.PROVIDERS)}")

        kwargs: dict = {"model": model}

        # Reasoning models (o1, o3, gpt-5 thinking) use reasoning_effort instead of temperature
        if reasoning_effort:
            kwargs["model_kwargs"] = {"reasoning_effort": reasoning_effort}
        else:
            kwargs["temperature"] = temperature

        self.llm: BaseChatModel = self.PROVIDERS[provider](**kwargs)
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.callbacks = callbacks or []

    def __str__(self) -> str:
        if self.reasoning_effort:
            return f"LLMClient({self.provider}/{self.model}, reasoning={self.reasoning_effort})"
        return f"LLMClient({self.provider}/{self.model})"

    def with_reasoning(self, reasoning_effort: str) -> "LLMClient":
        """Create a new client with reasoning enabled (same provider/model)."""
        return LLMClient(
            provider=self.provider,
            model=self.model,
            reasoning_effort=reasoning_effort,
        )

    def complete(self, prompt: str, metadata: dict | None = None) -> CompletionResult:
        """Text completion with token usage info.

        Args:
            prompt: The prompt text
            metadata: Optional metadata for tracing (e.g., {"langfuse_user_id": "..."})

        Returns:
            CompletionResult with content and token counts
        """
        # Build config with callbacks and optional metadata for Langfuse
        config = {}
        if self.callbacks:
            config["callbacks"] = self.callbacks
        if metadata:
            config["metadata"] = metadata

        response = self.llm.invoke(prompt, config=config if config else None)

        # Extract token usage from response metadata
        usage = response.response_metadata.get("token_usage", {})
        if not usage:
            # Anthropic uses different key
            usage = response.response_metadata.get("usage", {})

        return CompletionResult(
            content=response.content,
            total_tokens=usage.get("total_tokens", 0),
            prompt_tokens=usage.get("prompt_tokens", usage.get("input_tokens", 0)),
            completion_tokens=usage.get("completion_tokens", usage.get("output_tokens", 0)),
        )

    def complete_structured(self, prompt: str, output_schema: type[BaseModel]) -> BaseModel:
        """Completion with structured Pydantic output."""
        structured_llm = self.llm.with_structured_output(output_schema)
        return structured_llm.invoke(prompt)

    def batch(self, prompts: list[str]) -> list[str]:
        """Batch completion for multiple prompts."""
        responses = self.llm.batch(prompts)
        return [r.content for r in responses]

