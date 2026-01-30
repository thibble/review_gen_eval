"""Zero-shot ICLR CoT strategy: ICLR guidelines with chain-of-thought reasoning."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    COT_INSTRUCTIONS,
    ICLR_REVIEWER_GUIDE,
    RATING_FORMAT_COT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class ZeroShotICLRCoTStrategy(AbstractPromptStrategy):
    """ICLR reviewer guide with chain-of-thought reasoning via prompt."""

    name = "zero_shot_iclr_cot"

    def build_prompt(self, paper: Paper) -> str:
        """Build ICLR CoT review prompt."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Guidelines", ICLR_REVIEWER_GUIDE)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", f"{COT_INSTRUCTIONS}\n\n{RATING_FORMAT_COT}")

        return str(prompt)
