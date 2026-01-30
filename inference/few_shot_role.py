"""Few-shot role strategy: few-shot examples with expert reviewer persona."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    FEW_SHOT_ABSTRACT_ONLY_EXAMPLES,
    FEW_SHOT_CONTINUE,
    FEW_SHOT_INTRO,
    RATING_FORMAT,
    ROLE_PERSONA,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class FewShotRoleStrategy(AbstractPromptStrategy):
    """Few-shot with abstract-only examples and expert reviewer persona."""

    name = "few_shot_role"

    def build_prompt(self, paper: Paper) -> str:
        """Build few-shot prompt with role persona."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Persona", ROLE_PERSONA)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Example Reviews", f"{FEW_SHOT_INTRO}\n\n{FEW_SHOT_ABSTRACT_ONLY_EXAMPLES}")
        prompt.add_block("Task", f"{FEW_SHOT_CONTINUE}\n\n{format_paper_section(paper)}")
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
