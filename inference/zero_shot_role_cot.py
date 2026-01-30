"""Zero-shot role CoT strategy: role-based prompt with chain-of-thought reasoning."""

from data.schema import Paper
from inference.base import AbstractPromptStrategy
from inference.prompts import (
    COT_INSTRUCTIONS,
    RATING_FORMAT_COT,
    ROLE_PERSONA,
    TEMPORAL_CONTEXT,
    format_paper_section,
)


class ZeroShotRoleCoTStrategy(AbstractPromptStrategy):
    """Role-based prompt with chain-of-thought reasoning."""

    name = "zero_shot_role_cot"

    def build_prompt(self, paper: Paper) -> str:
        """Build role-based CoT review prompt."""
        prompt = self.joiner_class()

        prompt.add_block("Role", "You are a peer reviewer for ICLR. Follow these guidelines:")
        prompt.add_block("Persona", ROLE_PERSONA)
        prompt.add_block("Temporal Context", TEMPORAL_CONTEXT)
        prompt.add_block("Paper to Review", format_paper_section(paper))
        prompt.add_block("Instructions", f"{COT_INSTRUCTIONS}\n\n{RATING_FORMAT_COT}")

        return str(prompt)
