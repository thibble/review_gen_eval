"""Tests for PeerRead dataset loader."""

import pytest

from data.dataset import load_peerread, load_dataset, PEERREAD_ROOT


class TestLoadPeerread:
    """Tests for load_peerread function."""

    def test_load_test_split(self):
        """Test loading test split from ICLR 2017."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=5)

        assert len(papers) > 0
        assert len(papers) <= 5

        # Check paper structure
        paper = papers[0]
        assert paper.id
        assert paper.title
        assert paper.abstract
        assert paper.conference
        assert paper.decision in ["accepted", "rejected"]
        assert len(paper.reviews) > 0

    def test_reviews_have_required_fields(self):
        """Test that reviews have required fields."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=3)

        for paper in papers:
            for review in paper.reviews:
                assert review.recommendation >= 1
                assert review.recommendation <= 10
                assert review.review_text  # Should have review text

    def test_paper_content_extracted(self):
        """Test that paper content is extracted from parsed PDFs."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=3)

        # At least some papers should have extracted content
        has_content = any(len(p.paper_content) > len(p.abstract) for p in papers)
        assert has_content, "No papers have extracted PDF content"

    def test_filters_meta_reviews(self):
        """Test that meta-reviews are filtered out."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=10)

        for paper in papers:
            # All reviews should have recommendations (meta-reviews don't)
            for review in paper.reviews:
                assert review.recommendation is not None

    def test_max_papers_limit(self):
        """Test that max_papers limit is respected."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=2)
        assert len(papers) <= 2


class TestLoadDataset:
    """Tests for load_dataset with config dict."""

    def test_load_with_config(self):
        """Test loading with configuration dict."""
        config = {
            "source": "peerread",
            "split": "test",
            "max_papers": 5,
            "conferences": ["iclr_2017"],
        }

        papers = load_dataset(config)
        assert len(papers) > 0
        assert len(papers) <= 5

    def test_unknown_source_raises(self):
        """Test that unknown source raises ValueError."""
        config = {"source": "unknown"}
        with pytest.raises(ValueError, match="Unknown data source"):
            load_dataset(config)


class TestDataQuality:
    """Tests for data quality and consistency."""

    def test_accepted_papers_have_high_ratings(self):
        """Test that accepted papers generally have higher ratings."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=None)

        accepted = [p for p in papers if p.decision == "accepted"]
        rejected = [p for p in papers if p.decision == "rejected"]

        if accepted and rejected:
            avg_accepted = sum(p.human_avg_rating() for p in accepted) / len(accepted)
            avg_rejected = sum(p.human_avg_rating() for p in rejected) / len(rejected)

            # Accepted papers should have higher average ratings
            assert avg_accepted > avg_rejected, (
                f"Expected accepted ({avg_accepted:.2f}) > rejected ({avg_rejected:.2f})"
            )

    def test_all_papers_have_abstracts(self):
        """Test that all papers have abstracts."""
        papers = load_peerread(split="test", conference="iclr_2017", max_papers=None)

        for paper in papers:
            assert paper.abstract, f"Paper {paper.id} has no abstract"

