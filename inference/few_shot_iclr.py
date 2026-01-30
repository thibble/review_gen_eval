"""Few-shot ICLR strategy: ICLR guidelines with example reviews."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    FEW_SHOT_ABSTRACT_ONLY_EXAMPLES,
    ICLR_REVIEWER_GUIDE,
    RATING_FORMAT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class FewShotICLRStrategy(AbstractPromptStrategy):
    """ICLR reviewer guide with few-shot examples."""

    name = "few_shot_iclr"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot ICLR review prompt using StringJoiner."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Guidelines", ICLR_REVIEWER_GUIDE)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", FEW_SHOT_ABSTRACT_ONLY_EXAMPLES)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
