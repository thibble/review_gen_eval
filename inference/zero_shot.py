"""Zero-shot strategy: minimal baseline prompt."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import RATING_FORMAT, TEMPORAL_CONTEXT, format_paper_section


class ZeroShotStrategy(AbstractPromptStrategy):
    """Minimal baseline - just ask for a review and rating."""

    name = "zero_shot"

    def build_prompt(self, paper: Paper) -> str:
        """Build minimal review prompt."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
