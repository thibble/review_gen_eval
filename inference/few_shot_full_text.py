"""Few-shot strategy with full-text examples (includes complete paper content)."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    FEW_SHOT_CONTINUE,
    FEW_SHOT_EXAMPLES,
    RATING_FORMAT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)

FEW_SHOT_INTRO_FULL_TEXT = "Here are examples of high-quality reviews (showing full paper text and corresponding reviews):"


class FewShotFullTextStrategy(AbstractPromptStrategy):
    """Few-shot examples with full paper content.

    Includes complete paper text in each example, which may cause models
    to copy paper structure rather than review structure.
    """

    name = "few_shot_full_text"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot review prompt with full-text examples."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", f"{FEW_SHOT_INTRO_FULL_TEXT}\n\n{FEW_SHOT_EXAMPLES}")
        prompt.add_block("Task", f"{FEW_SHOT_CONTINUE}\n\n{format_paper_section(paper)}")
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
