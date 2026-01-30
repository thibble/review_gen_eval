"""Progressive output writer with resume support."""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from data.schema import GeneratedReview, Paper

logger = logging.getLogger(__name__)


@dataclass
class ProgressState:
    """Tracks progress across runs for resume support."""

    run_id: str
    started_at: str
    config: str
    total_papers: int
    strategies: dict[str, dict[str, list[str]]]  # strategy -> {completed, failed, pending}
    last_updated: str
    # LLM judge progress: comparison_id -> {completed, failed, pending}
    judge: dict[str, list[str]] | None = None


class ProgressiveWriter:
    """Saves reviews immediately and tracks progress for resume."""

    def __init__(self, output_dir: Path, run_id: str, config_path: str):
        """Initialize writer.

        Args:
            output_dir: Base output directory
            run_id: Unique run identifier
            config_path: Path to config file used
        """
        self.output_dir = Path(output_dir)
        self.run_id = run_id
        self.reviews_dir = self.output_dir / "reviews"
        self.progress_file = self.output_dir / "progress.json"
        self.config_path = config_path
        self._progress: ProgressState | None = None

    def init_progress(self, paper_ids: list[str], strategies: list[str]) -> None:
        """Initialize or load existing progress.

        Args:
            paper_ids: List of paper IDs to process
            strategies: List of strategy names to run
        """
        if self.progress_file.exists():
            self._progress = self._load_progress()
            logger.info(f"Resuming run {self._progress.run_id}")
        else:
            self._progress = ProgressState(
                run_id=self.run_id,
                started_at=datetime.utcnow().isoformat() + "Z",
                config=self.config_path,
                total_papers=len(paper_ids),
                strategies={
                    s: {"completed": [], "failed": [], "pending": list(paper_ids)}
                    for s in strategies
                },
                last_updated=datetime.utcnow().isoformat() + "Z",
            )
            self._save_progress()

    def is_completed(self, strategy: str, paper_id: str) -> bool:
        """Check if a paper was already processed (for resume).

        Args:
            strategy: Strategy name
            paper_id: Paper ID

        Returns:
            True if paper was already processed
        """
        if not self._progress:
            return False
        return paper_id in self._progress.strategies[strategy]["completed"]

    def get_pending(self, strategy: str) -> list[str]:
        """Get list of papers not yet processed.

        Args:
            strategy: Strategy name

        Returns:
            List of pending paper IDs
        """
        if not self._progress:
            return []
        return self._progress.strategies.get(strategy, {}).get("pending", [])

    def add_strategy(self, strategy: str, paper_ids: list[str]) -> None:
        """Add a new strategy to progress tracking (for dynamic strategies like human_styled).

        Args:
            strategy: Strategy name to add
            paper_ids: List of paper IDs to process
        """
        if not self._progress:
            return
        if strategy not in self._progress.strategies:
            self._progress.strategies[strategy] = {
                "completed": [],
                "failed": [],
                "pending": list(paper_ids),
            }
            self._save_progress()

    def save_review(self, review: GeneratedReview, metadata: dict | None = None) -> None:
        """Save a single review immediately after generation.

        Args:
            review: Generated review to save
            metadata: Optional additional metadata
        """
        strategy_dir = self.reviews_dir / review.strategy
        strategy_dir.mkdir(parents=True, exist_ok=True)

        review_file = strategy_dir / f"paper_{review.paper_id}.json"

        # Build JSON (prompt goes to debug folder, not here)
        data = {
            "paper_id": review.paper_id,
            "strategy": review.strategy,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "rating": review.rating,
            "tokens_used": review.tokens_used,
            "generation_time_sec": review.generation_time_sec,
            **(metadata or {}),
        }

        # Add model info (prompt goes to debug folder)
        if review.debug:
            data["model"] = review.debug.model
            if review.debug.reasoning_effort:
                data["reasoning_effort"] = review.debug.reasoning_effort

        # review_text stays in JSON (needed for evaluation)
        data["review_text"] = review.review_text

        with open(review_file, "w") as f:
            json.dump(data, f, indent=2)

        # Save debug files (prompt.md and review.md) in separate folder
        self._save_debug_files(review)

        # Update progress
        self._mark_completed(review.strategy, review.paper_id)

    def _save_debug_files(self, review: GeneratedReview) -> None:
        """Save prompt and review as readable markdown files."""
        debug_dir = self.reviews_dir / review.strategy / f"paper_{review.paper_id}_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)

        # Save review.md (readable version)
        review_md = debug_dir / "review.md"
        with open(review_md, "w") as f:
            f.write(f"# Review for Paper {review.paper_id}\n\n")
            f.write(f"**Strategy:** {review.strategy}\n")
            f.write(f"**Rating:** {review.rating}/10\n\n")
            f.write("---\n\n")
            f.write(review.review_text)

        # Save prompt.md if available
        if review.debug and review.debug.prompt:
            prompt_md = debug_dir / "prompt.md"
            with open(prompt_md, "w") as f:
                f.write(f"# Prompt for Paper {review.paper_id}\n\n")
                f.write(f"**Model:** {review.debug.model}\n")
                if review.debug.reasoning_effort:
                    f.write(f"**Reasoning Effort:** {review.debug.reasoning_effort}\n")
                f.write("\n---\n\n")
                f.write(review.debug.prompt)

    def mark_failed(self, strategy: str, paper_id: str, error: str) -> None:
        """Mark a paper as failed.

        Args:
            strategy: Strategy name
            paper_id: Paper ID
            error: Error message
        """
        if self._progress:
            strat = self._progress.strategies[strategy]
            if paper_id in strat["pending"]:
                strat["pending"].remove(paper_id)
            if paper_id not in strat["failed"]:
                strat["failed"].append(paper_id)
            self._save_progress()
            logger.error(f"Failed to process {paper_id} with {strategy}: {error}")

    # --- Judge progress tracking ---

    def init_judge_progress(self, comparison_ids: list[str]) -> None:
        """Initialize or sync judge comparison progress.

        On resume, scans llm_judge folder for existing JSON files to sync
        completed/pending lists (handles case where files were saved but
        progress.json wasn't updated before interrupt).

        Supports multiple evaluator runs by adding new comparison_ids to pending.
        """
        if not self._progress:
            return

        # Scan disk for completed judgments
        completed_on_disk = self._scan_completed_judgments()

        if self._progress.judge is None:
            # Fresh start
            pending = [cid for cid in comparison_ids if cid not in completed_on_disk]
            self._progress.judge = {
                "completed": list(completed_on_disk),
                "failed": [],
                "pending": pending,
            }
        else:
            # Resume or additional evaluator run: sync with disk and add new tasks
            already_completed = set(self._progress.judge["completed"])
            already_pending = set(self._progress.judge["pending"])
            already_failed = set(self._progress.judge.get("failed", []))
            all_known = already_completed | already_pending | already_failed

            # Find new comparison_ids not yet tracked (from second llm_judge run)
            new_ids = [cid for cid in comparison_ids if cid not in all_known]
            if new_ids:
                # Add new tasks, excluding any already completed on disk
                new_pending = [cid for cid in new_ids if cid not in completed_on_disk]
                self._progress.judge["pending"].extend(new_pending)
                # Add any that were found on disk as completed
                new_completed = [cid for cid in new_ids if cid in completed_on_disk]
                self._progress.judge["completed"].extend(new_completed)

            # Sync existing with what's actually on disk
            newly_found = completed_on_disk - already_completed
            if newly_found:
                logger.info(f"Found {len(newly_found)} additional completed judgments on disk")
                self._progress.judge["completed"].extend(newly_found)
                # Remove from pending
                self._progress.judge["pending"] = [
                    cid for cid in self._progress.judge["pending"]
                    if cid not in newly_found
                ]
        self._save_progress()

    def _scan_completed_judgments(self) -> set[str]:
        """Scan all llm_judge* folders for completed judgment JSON files."""
        completed = set()

        # Scan all llm_judge folders (llm_judge, llm_judge_human_styled, etc.)
        for judge_dir in self.output_dir.glob("llm_judge*"):
            if not judge_dir.is_dir():
                continue
            for json_file in judge_dir.glob("paper_*.json"):
                if json_file.is_dir():
                    continue
                # Extract comparison_id from filename (e.g., "paper_330_a_vs_b.json")
                comparison_id = json_file.stem  # removes .json
                completed.add(comparison_id)
        return completed

    def is_judge_completed(self, comparison_id: str) -> bool:
        """Check if a comparison was already judged."""
        if not self._progress or not self._progress.judge:
            return False
        return comparison_id in self._progress.judge["completed"]

    def get_pending_judge(self) -> list[str]:
        """Get list of pending judge comparisons."""
        if not self._progress or not self._progress.judge:
            return []
        return self._progress.judge["pending"]

    def mark_judge_completed(self, comparison_id: str) -> None:
        """Mark a judge comparison as completed."""
        if self._progress and self._progress.judge:
            if comparison_id in self._progress.judge["pending"]:
                self._progress.judge["pending"].remove(comparison_id)
            if comparison_id not in self._progress.judge["completed"]:
                self._progress.judge["completed"].append(comparison_id)
            self._progress.last_updated = datetime.utcnow().isoformat() + "Z"
            self._save_progress()

    def mark_judge_failed(self, comparison_id: str, error: str) -> None:
        """Mark a judge comparison as failed."""
        if self._progress and self._progress.judge:
            if comparison_id in self._progress.judge["pending"]:
                self._progress.judge["pending"].remove(comparison_id)
            if comparison_id not in self._progress.judge["failed"]:
                self._progress.judge["failed"].append(comparison_id)
            self._save_progress()
            logger.error(f"Failed judge comparison {comparison_id}: {error}")

    def _mark_completed(self, strategy: str, paper_id: str) -> None:
        """Move paper from pending to completed."""
        if self._progress:
            strat = self._progress.strategies[strategy]
            if paper_id in strat["pending"]:
                strat["pending"].remove(paper_id)
            if paper_id not in strat["completed"]:
                strat["completed"].append(paper_id)
            self._progress.last_updated = datetime.utcnow().isoformat() + "Z"
            self._save_progress()

    def _save_progress(self) -> None:
        """Save progress file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.progress_file, "w") as f:
            json.dump(asdict(self._progress), f, indent=2)

    def get_progress_data(self) -> dict:
        """Return progress as a dict for display purposes."""
        if self._progress:
            return asdict(self._progress)
        return {}

    def _load_progress(self) -> ProgressState:
        """Load existing progress."""
        with open(self.progress_file) as f:
            data = json.load(f)
        return ProgressState(**data)

    def load_completed_reviews(self, strategy: str) -> list[GeneratedReview]:
        """Load all completed reviews for a strategy (for evaluation).

        Args:
            strategy: Strategy name

        Returns:
            List of generated reviews
        """
        strategy_dir = self.reviews_dir / strategy
        if not strategy_dir.exists():
            return []

        reviews = []
        for review_file in strategy_dir.glob("paper_*.json"):
            with open(review_file) as f:
                data = json.load(f)
            reviews.append(
                GeneratedReview(
                    paper_id=data["paper_id"],
                    strategy=data["strategy"],
                    review_text=data["review_text"],
                    rating=data["rating"],
                    raw_response="",  # Not stored in individual files
                    tokens_used=data.get("tokens_used", 0),
                    generation_time_sec=data.get("generation_time_sec", 0),
                )
            )
        return reviews

    def save_results(self, results: dict, filename: str = "results.json") -> None:
        """Save evaluation results.

        Args:
            results: Results dictionary to save
            filename: Output filename
        """
        results_dir = self.output_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        with open(results_dir / filename, "w") as f:
            json.dump(results, f, indent=2)

    def save_ground_truth(self, papers: list[Paper]) -> None:
        """Save human reviews as ground truth for comparison.

        Args:
            papers: List of papers with human reviews
        """
        gt_dir = self.reviews_dir / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)

        for paper in papers:
            if not paper.reviews:
                continue

            # Save each human review for this paper
            paper_data = {
                "paper_id": paper.id,
                "title": paper.title,
                "decision": paper.decision,
                "num_reviews": len(paper.reviews),
                "avg_rating": paper.human_avg_rating(),
                "reviews": [],
            }

            for i, review in enumerate(paper.reviews):
                paper_data["reviews"].append({
                    "reviewer_id": review.reviewer_id or f"reviewer_{i+1}",
                    "rating": review.recommendation,
                    "confidence": review.confidence,
                    "review_text": review.review_text,
                })

            review_file = gt_dir / f"paper_{paper.id}.json"
            with open(review_file, "w") as f:
                json.dump(paper_data, f, indent=2)

        logger.info(f"Saved ground truth reviews for {len(papers)} papers to {gt_dir}")

