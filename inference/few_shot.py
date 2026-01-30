"""Few-shot strategy with abstract-only examples.

This strategy tests whether models learn better review formatting when
few-shot examples contain only abstracts rather than full papers.

Hypothesis: Full few-shot examples may cause models to copy paper
structure rather than review structure, because there's much more paper
content than review content in each example.
"""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    FEW_SHOT_ABSTRACT_ONLY_EXAMPLES,
    FEW_SHOT_CONTINUE,
    FEW_SHOT_INTRO,
    RATING_FORMAT,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class FewShotStrategy(AbstractPromptStrategy):
    """Few-shot with abstract-only examples to avoid structure copying."""

    name = "few_shot"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot prompt with abstract-only examples."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", f"{FEW_SHOT_INTRO}\n\n{FEW_SHOT_ABSTRACT_ONLY_EXAMPLES}")
        prompt.add_block("Task", f"{FEW_SHOT_CONTINUE}\n\n{format_paper_section(paper)}")
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
