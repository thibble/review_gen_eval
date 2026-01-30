"""PeerRead dataset loader."""

import json
import logging
from pathlib import Path

from data.schema import Paper, Review

logger = logging.getLogger(__name__)

# Path to PeerRead data
PEERREAD_ROOT = Path(__file__).parent / "peerread"


def _parse_authors(authors_field) -> list[str]:
    """Parse authors from various formats."""
    if isinstance(authors_field, list):
        return authors_field
    if isinstance(authors_field, str):
        # Split by comma, clean up
        return [a.strip() for a in authors_field.split(",") if a.strip()]
    return []


def _extract_paper_content(parsed_pdf_path: Path) -> str:
    """Extract full paper text from parsed PDF JSON."""
    if not parsed_pdf_path.exists():
        return ""

    try:
        with open(parsed_pdf_path) as f:
            data = json.load(f)

        metadata = data.get("metadata", {})
        sections = metadata.get("sections", [])

        # Combine all section texts
        parts = []
        for section in sections:
            heading = section.get("heading", "")
            text = section.get("text", "")
            if heading:
                parts.append(f"## {heading}\n\n{text}")
            elif text:
                parts.append(text)

        return "\n\n".join(parts)
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"Failed to parse {parsed_pdf_path}: {e}")
        return ""


def _parse_review(review_data: dict) -> Review | None:
    """Parse a single review from PeerRead format."""
    # Skip meta-reviews and empty reviews
    if review_data.get("IS_META_REVIEW") or review_data.get("is_meta_review"):
        return None

    # Must have a recommendation score
    recommendation = review_data.get("RECOMMENDATION")
    if recommendation is None:
        return None

    return Review(
        reviewer_id=review_data.get("OTHER_KEYS"),
        recommendation=int(recommendation),
        confidence=review_data.get("REVIEWER_CONFIDENCE"),
        originality=review_data.get("ORIGINALITY"),
        soundness=review_data.get("SOUNDNESS_CORRECTNESS"),
        clarity=review_data.get("CLARITY"),
        review_text=review_data.get("comments", ""),
    )


def load_peerread(
    split: str = "test",
    conference: str = "iclr_2017",
    max_papers: int | None = None,
    max_paper_chars: int | None = None,
) -> list[Paper]:
    """Load papers from PeerRead dataset.

    Args:
        split: Dataset split ("train", "dev", "test")
        conference: Conference folder name (e.g., "iclr_2017")
        max_papers: Maximum number of papers to load (None = all)
        max_paper_chars: Max characters for paper_content (truncate to avoid API limits)

    Returns:
        List of Paper objects with reviews and parsed content
    """
    reviews_dir = PEERREAD_ROOT / conference / split / "reviews"
    parsed_pdfs_dir = PEERREAD_ROOT / conference / split / "parsed_pdfs"

    if not reviews_dir.exists():
        raise FileNotFoundError(f"Reviews directory not found: {reviews_dir}")

    papers = []
    review_files = sorted(reviews_dir.glob("*.json"))

    if max_papers:
        review_files = review_files[:max_papers]

    for review_file in review_files:
        try:
            with open(review_file) as f:
                data = json.load(f)

            paper_id = data.get("id", review_file.stem)

            # Parse reviews (filter out meta-reviews and those without scores)
            reviews = []
            for r in data.get("reviews", []):
                parsed = _parse_review(r)
                if parsed:
                    reviews.append(parsed)

            # Skip papers with no valid reviews
            if not reviews:
                logger.debug(f"Skipping {paper_id}: no valid reviews")
                continue

            # Load parsed PDF content
            parsed_pdf_path = parsed_pdfs_dir / f"{paper_id}.pdf.json"
            paper_content = _extract_paper_content(parsed_pdf_path)

            # Use abstract if no parsed content
            if not paper_content:
                paper_content = data.get("abstract", "")

            # Truncate to avoid API token limits
            if max_paper_chars and len(paper_content) > max_paper_chars:
                logger.debug(f"Truncating {paper_id}: {len(paper_content)} -> {max_paper_chars} chars")
                paper_content = paper_content[:max_paper_chars] + "\n\n[... truncated ...]"

            paper = Paper(
                id=str(paper_id),
                title=data.get("title", ""),
                authors=_parse_authors(data.get("authors", [])),
                conference=data.get("conference", conference),
                decision="accepted" if data.get("accepted") else "rejected",
                abstract=data.get("abstract", ""),
                paper_content=paper_content,
                reviews=reviews,
                meta_review=None,  # Could extract from IS_META_REVIEW entries
            )
            papers.append(paper)

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to load {review_file}: {e}")
            continue

    logger.info(f"Loaded {len(papers)} papers from {conference}/{split}")
    return papers


def load_dataset(config: dict) -> list[Paper]:
    """Load dataset based on configuration.

    Args:
        config: Data configuration dict with keys:
            - source: "peerread"
            - split: "train", "dev", or "test"
            - max_papers: Optional limit
            - conferences: Optional list of conferences

    Returns:
        List of Paper objects
    """
    source = config.get("source", "peerread")

    if source != "peerread":
        raise ValueError(f"Unknown data source: {source}")

    split = config.get("split", "test")
    max_papers = config.get("max_papers")
    max_paper_chars = config.get("max_paper_chars")  # Truncate long papers
    conferences = config.get("conferences", ["iclr_2017"])

    # Map conference names to folder names
    conference_map = {
        "ICLR 2017": "iclr_2017",
        "iclr_2017": "iclr_2017",
    }

    all_papers = []
    for conf in conferences:
        conf_folder = conference_map.get(conf, conf)
        try:
            papers = load_peerread(
                split=split,
                conference=conf_folder,
                max_papers=max_papers,
                max_paper_chars=max_paper_chars,
            )
            all_papers.extend(papers)
        except FileNotFoundError as e:
            logger.warning(f"Skipping {conf}: {e}")

    return all_papers

