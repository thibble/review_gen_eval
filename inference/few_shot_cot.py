"""Few-shot strategy with chain-of-thought reasoning.

Combines abstract-only few-shot examples with CoT analysis steps.
"""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    COT_INSTRUCTIONS,
    FEW_SHOT_ABSTRACT_ONLY_EXAMPLES,
    FEW_SHOT_CONTINUE,
    FEW_SHOT_INTRO,
    RATING_FORMAT_COT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class FewShotCoTStrategy(AbstractPromptStrategy):
    """Few-shot with abstract-only examples and chain-of-thought reasoning."""

    name = "few_shot_cot"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot prompt with abstract-only examples and CoT."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", f"{FEW_SHOT_INTRO}\n\n{FEW_SHOT_ABSTRACT_ONLY_EXAMPLES}")
        prompt.add_block("Task", f"{FEW_SHOT_CONTINUE}\n\n{format_paper_section(paper)}")
        prompt.add_block("Instructions", f"{COT_INSTRUCTIONS}\n\n{RATING_FORMAT_COT}")

        return str(prompt)
