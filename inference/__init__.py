"""Review generation via different prompting strategies."""

from inference.base import AbstractPromptStrategy, extract_rating
from inference.few_shot import FewShotStrategy
from inference.few_shot_cot import FewShotCoTStrategy
from inference.few_shot_full_text import FewShotFullTextStrategy
from inference.few_shot_iclr import FewShotICLRStrategy
from inference.few_shot_iclr_cot import FewShotICLRCoTStrategy
from inference.few_shot_role import FewShotRoleStrategy
from inference.few_shot_role_cot import FewShotRoleCoTStrategy
from inference.string_joiner import (
    JOINERS,
    MarkdownJoiner,
    StringJoiner,
    XMLJoiner,
    get_joiner_class,
)
from inference.zero_shot_iclr import ZeroShotICLRStrategy
from inference.zero_shot_iclr_cot import ZeroShotICLRCoTStrategy
from inference.zero_shot_role import ZeroShotRoleStrategy
from inference.zero_shot_role_cot import ZeroShotRoleCoTStrategy
from inference.zero_shot import ZeroShotStrategy
from llm.client import LLMClient
from llm.tracer import LLMTracer

# Strategy registry
STRATEGIES = {
    "zero_shot": ZeroShotStrategy,
    "zero_shot_role": ZeroShotRoleStrategy,
    "zero_shot_role_cot": ZeroShotRoleCoTStrategy,
    "zero_shot_iclr": ZeroShotICLRStrategy,
    "few_shot": FewShotStrategy,
    "few_shot_full_text": FewShotFullTextStrategy,
    "few_shot_iclr": FewShotICLRStrategy,
    "few_shot_iclr_cot": FewShotICLRCoTStrategy,
    "few_shot_cot": FewShotCoTStrategy,
    "few_shot_role": FewShotRoleStrategy,
    "few_shot_role_cot": FewShotRoleCoTStrategy,
    "zero_shot_iclr_cot": ZeroShotICLRCoTStrategy,
}


def get_strategy(
    name: str,
    llm_client: LLMClient,
    tracer: LLMTracer | None = None,
    separator_style: str = "markdown",
) -> AbstractPromptStrategy:
    """Get strategy by name.

    Args:
        name: Strategy name (e.g., "zero_shot")
        llm_client: LLM client for completions
        tracer: Optional tracer for debugging
        separator_style: "markdown" or "xml" for prompt section formatting

    Returns:
        Instantiated strategy

    Raises:
        ValueError: If strategy name is unknown
    """
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {name}. Choose from {list(STRATEGIES)}")
    joiner_class = get_joiner_class(separator_style)
    return STRATEGIES[name](llm_client, tracer, joiner_class=joiner_class)


__all__ = [
    "AbstractPromptStrategy",
    "extract_rating",
    "get_strategy",
    "get_joiner_class",
    "STRATEGIES",
    "JOINERS",
    "StringJoiner",
    "MarkdownJoiner",
    "XMLJoiner",
    "ZeroShotStrategy",
    "ZeroShotRoleStrategy",
    "ZeroShotRoleCoTStrategy",
    "ZeroShotICLRStrategy",
    "FewShotStrategy",
    "FewShotFullTextStrategy",
    "FewShotICLRStrategy",
    "FewShotICLRCoTStrategy",
    "FewShotCoTStrategy",
    "FewShotRoleStrategy",
    "FewShotRoleCoTStrategy",
    "ZeroShotICLRCoTStrategy",
]
