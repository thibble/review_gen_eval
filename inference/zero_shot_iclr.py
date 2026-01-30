"""Zero-shot ICLR strategy: uses ICLR reviewer guidelines."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    ICLR_REVIEWER_GUIDE,
    RATING_FORMAT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class ZeroShotICLRStrategy(AbstractPromptStrategy):
    """ICLR reviewer guide based strategy."""

    name = "zero_shot_iclr"

    def build_prompt(self, paper: Paper) -> str:
        """Build ICLR-guided review prompt."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Guidelines", ICLR_REVIEWER_GUIDE)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
