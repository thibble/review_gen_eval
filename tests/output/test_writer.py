"""Tests for progressive writer with resume support."""

import json
import tempfile
from pathlib import Path

import pytest

from data.schema import GeneratedReview
from output.writer import ProgressiveWriter


class TestProgressiveWriter:
    """Tests for ProgressiveWriter."""

    def test_init_creates_directories(self):
        """Test that writer creates output directories on init."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["1", "2", "3"], ["zero_shot"])

            # Progress file is created on init
            assert writer.progress_file.exists()
            # output_dir is created (holds progress.json)
            assert writer.output_dir.exists()

    def test_init_progress_creates_tracking(self):
        """Test that init_progress creates progress tracking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["1", "2", "3"], ["zero_shot", "zero_shot_iclr"])

            # Load progress and verify
            with open(writer.progress_file) as f:
                progress = json.load(f)

            assert progress["run_id"] == "test_run"
            assert progress["total_papers"] == 3
            assert "zero_shot" in progress["strategies"]
            assert progress["strategies"]["zero_shot"]["pending"] == ["1", "2", "3"]
            assert progress["strategies"]["zero_shot"]["completed"] == []

    def test_save_review_creates_file(self, sample_generated_review):
        """Test that save_review creates individual review file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["304"], ["zero_shot_iclr"])

            writer.save_review(sample_generated_review)

            # Check file exists
            review_file = writer.reviews_dir / "zero_shot_iclr" / "paper_304.json"
            assert review_file.exists()

            with open(review_file) as f:
                data = json.load(f)

            assert data["paper_id"] == "304"
            assert data["strategy"] == "zero_shot_iclr"
            assert data["rating"] == 7

    def test_save_review_updates_progress(self, sample_generated_review):
        """Test that save_review updates progress tracking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["304", "305"], ["zero_shot_iclr"])

            writer.save_review(sample_generated_review)

            # Check progress updated
            with open(writer.progress_file) as f:
                progress = json.load(f)

            assert "304" in progress["strategies"]["zero_shot_iclr"]["completed"]
            assert "304" not in progress["strategies"]["zero_shot_iclr"]["pending"]

    def test_is_completed(self, sample_generated_review):
        """Test is_completed check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["304", "305"], ["zero_shot_iclr"])

            # Not completed yet
            assert not writer.is_completed("zero_shot_iclr", "304")

            # Save and check again
            writer.save_review(sample_generated_review)
            assert writer.is_completed("zero_shot_iclr", "304")

    def test_get_pending(self):
        """Test get_pending returns correct papers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["1", "2", "3"], ["test_strategy"])

            pending = writer.get_pending("test_strategy")
            assert pending == ["1", "2", "3"]

    def test_mark_failed(self):
        """Test mark_failed updates progress correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["1", "2"], ["test_strategy"])

            writer.mark_failed("test_strategy", "1", "API error")

            with open(writer.progress_file) as f:
                progress = json.load(f)

            assert "1" in progress["strategies"]["test_strategy"]["failed"]
            assert "1" not in progress["strategies"]["test_strategy"]["pending"]

    def test_load_completed_reviews(self, sample_generated_review):
        """Test loading completed reviews for evaluation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer.init_progress(["304"], ["zero_shot_iclr"])
            writer.save_review(sample_generated_review)

            reviews = writer.load_completed_reviews("zero_shot_iclr")

            assert len(reviews) == 1
            assert reviews[0].paper_id == "304"
            assert reviews[0].rating == 7

    def test_resume_existing_progress(self, sample_generated_review):
        """Test that resuming loads existing progress."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # First run
            writer1 = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer1.init_progress(["304", "305"], ["zero_shot_iclr"])
            writer1.save_review(sample_generated_review)

            # Second run (resume)
            writer2 = ProgressiveWriter(Path(tmpdir), "test_run", "config.yaml")
            writer2.init_progress(["304", "305"], ["zero_shot_iclr"])

            # Should recognize 304 as completed
            assert writer2.is_completed("zero_shot_iclr", "304")
            assert not writer2.is_completed("zero_shot_iclr", "305")

