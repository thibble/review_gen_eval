"""StringJoiner: accumulates titled blocks and renders with configurable separators."""

from abc import ABC, abstractmethod


class StringJoiner(ABC):
    """Accumulates titled blocks, renders via __str__."""

    def __init__(self):
        self.blocks: list[tuple[str, str]] = []

    def add_block(self, title: str, content: str) -> "StringJoiner":
        """Add a titled block. Chainable."""
        self.blocks.append((title, content))
        return self

    @abstractmethod
    def __str__(self) -> str:
        """Render all blocks with appropriate separators."""
        pass


class MarkdownJoiner(StringJoiner):
    """Renders blocks as markdown sections with --- separators."""

    def __str__(self) -> str:
        parts = []
        for title, content in self.blocks:
            if title:
                parts.append(f"## {title}\n\n{content}")
            else:
                parts.append(content)
        return "\n\n---\n\n".join(parts)


class XMLJoiner(StringJoiner):
    """Renders blocks as XML tags."""

    def __str__(self) -> str:
        parts = []
        for title, content in self.blocks:
            tag = title.lower().replace(" ", "_") if title else "content"
            parts.append(f"<{tag}>\n{content}\n</{tag}>")
        return "\n\n".join(parts)


JOINERS: dict[str, type[StringJoiner]] = {
    "markdown": MarkdownJoiner,
    "xml": XMLJoiner,
}


def get_joiner_class(style: str = "markdown") -> type[StringJoiner]:
    """Get joiner class by style name."""
    return JOINERS.get(style, MarkdownJoiner)
