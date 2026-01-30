"""Zero-shot role strategy: role-based prompt with emphasis on objectivity."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    RATING_FORMAT,
    ROLE_PERSONA,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class ZeroShotRoleStrategy(AbstractPromptStrategy):
    """Role-based prompt with emphasis on objectivity and scientific rigor."""

    name = "zero_shot_role"

    def build_prompt(self, paper: Paper) -> str:
        """Build role-based review prompt."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Persona", ROLE_PERSONA)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", RATING_FORMAT)

        return str(prompt)
