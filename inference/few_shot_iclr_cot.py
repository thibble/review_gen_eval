"""Few-shot ICLR CoT strategy: ICLR guidelines with examples and chain-of-thought."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    COT_INSTRUCTIONS,
    FEW_SHOT_ABSTRACT_ONLY_EXAMPLES,
    ICLR_REVIEWER_GUIDE,
    RATING_FORMAT_COT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class FewShotICLRCoTStrategy(AbstractPromptStrategy):
    """ICLR reviewer guide with few-shot examples and chain-of-thought reasoning."""

    name = "few_shot_iclr_cot"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot ICLR CoT review prompt using StringJoiner."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Guidelines", ICLR_REVIEWER_GUIDE)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", FEW_SHOT_ABSTRACT_ONLY_EXAMPLES)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", f"{COT_INSTRUCTIONS}\n\n{RATING_FORMAT_COT}")

        return str(prompt)
