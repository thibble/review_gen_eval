"""Absolute quality evaluator: rate each review independently on 0-10 scale."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from data.schema import GeneratedReview, Paper
from evaluation.base import AbstractEvaluator, EvaluationResult
from llm.client import LLMClient

if TYPE_CHECKING:
    from llm.parallel import ParallelExecutor
    from output.writer import ProgressiveWriter

logger = logging.getLogger(__name__)

QUALITY_PROMPT = """You are an expert scientific reviewer evaluating the quality of a peer review.

## Paper Being Reviewed
**Title:** {title}

**Abstract:** {abstract}

## Full Paper Content
{paper_content}

---

## Review to Evaluate
{review_text}

---

## Evaluation Criteria
Rate this review on a 0-10 scale based on:

1. **Technical Accuracy (0-3)**: Does the review correctly identify real strengths and weaknesses? Are technical claims accurate?

2. **Specificity (0-3)**: Does it provide concrete, actionable feedback with specific references to the paper (sections, equations, figures)?

3. **Constructiveness (0-2)**: Does it help authors improve their work? Is the tone professional?

4. **Coverage (0-2)**: Does it address key aspects: novelty, methodology, experiments, clarity, and related work?

First, briefly evaluate each criterion (1-2 sentences each).
Then provide your final score as an integer from 0-10.

Format your response as:
Technical Accuracy: [score/3] - [brief justification]
Specificity: [score/3] - [brief justification]
Constructiveness: [score/2] - [brief justification]
Coverage: [score/2] - [brief justification]

FINAL SCORE: [0-10]"""


def parse_quality_score(response: str) -> dict:
    """Parse quality score and subscores from judge response.

    Returns:
        Dict with "score" (0-10), "subscores" dict, and "raw_response"
    """
    result = {"score": None, "subscores": {}, "raw_response": response}

    # Extract FINAL SCORE
    final_match = re.search(r"FINAL SCORE:\s*(\d+)", response, re.IGNORECASE)
    if final_match:
        result["score"] = min(10, max(0, int(final_match.group(1))))
    else:
        raise ValueError(f"Could not parse FINAL SCORE from judge response: {response[-200:]}")

    # Extract subscores
    subscore_patterns = [
        (r"Technical Accuracy:\s*(\d+)/3", "technical_accuracy", 3),
        (r"Specificity:\s*(\d+)/3", "specificity", 3),
        (r"Constructiveness:\s*(\d+)/2", "constructiveness", 2),
        (r"Coverage:\s*(\d+)/2", "coverage", 2),
    ]
    for pattern, name, max_val in subscore_patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            result["subscores"][name] = min(max_val, max(0, int(match.group(1))))

    return result


class AbsoluteQualityEvaluator(AbstractEvaluator):
    """Evaluates reviews using absolute quality scoring (0-10 scale)."""

    name = "absolute_quality"

    def __init__(
        self,
        llm_client: LLMClient,
        include_human: bool = True,
        output_dir: Path | None = None,
        writer: ProgressiveWriter | None = None,
        executor: ParallelExecutor | None = None,
        on_progress: callable | None = None,
        run_id: str | None = None,
        sample_papers: int | None = None,
    ):
        """Initialize evaluator.

        Args:
            llm_client: LLM client for judge completions
            include_human: Whether to include human reviews in evaluation
            output_dir: If provided, save rating logs to output_dir/absolute_quality/
            writer: If provided, track progress for resume support
            executor: If provided, run ratings in parallel
            on_progress: Callback after each rating completes
            run_id: Optional run ID for Langfuse session grouping
            sample_papers: If set, randomly sample this many papers
        """
        self.llm = llm_client
        self.include_human = include_human
        self.output_dir = Path(output_dir) if output_dir else None
        self.writer = writer
        self.executor = executor
        self.on_progress = on_progress
        self.run_id = run_id
        self.sample_papers = sample_papers
        self._quality_dir: Path | None = None
        if self.output_dir:
            self._quality_dir = self.output_dir / "absolute_quality"
            self._quality_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> EvaluationResult:
        """Rate each review on 0-10 scale.

        Args:
            papers: Papers with human reviews
            generated_reviews: Strategy name -> list of generated reviews

        Returns:
            EvaluationResult with quality scores per strategy
        """
        papers_by_id = {p.id: p for p in papers}

        # Build all rating tasks
        tasks = []
        for strategy, reviews in generated_reviews.items():
            for review in reviews:
                paper = papers_by_id.get(review.paper_id)
                if not paper:
                    continue
                tasks.append({
                    "task_id": f"{strategy}_{review.paper_id}",
                    "paper": paper,
                    "strategy": strategy,
                    "review_text": review.review_text,
                })

        # Add human reviews if enabled
        if self.include_human:
            for paper in papers:
                if paper.reviews:
                    tasks.append({
                        "task_id": f"human_{paper.id}",
                        "paper": paper,
                        "strategy": "human",
                        "review_text": paper.reviews[0].review_text,
                    })

        # Filter completed tasks (check disk)
        if self._quality_dir:
            completed_ids = {f.stem for f in self._quality_dir.glob("*.json")}
            pending_tasks = [t for t in tasks if t["task_id"] not in completed_ids]
            logger.info(f"Quality: {len(pending_tasks)} pending, {len(tasks) - len(pending_tasks)} completed")
        else:
            pending_tasks = tasks

        # Run ratings
        if self.executor and pending_tasks:
            logger.info(f"Running {len(pending_tasks)} quality ratings in parallel")
            self.executor.map(
                self._process_task,
                pending_tasks,
                get_id=lambda t: t["task_id"],
            )
        else:
            for task in pending_tasks:
                try:
                    self._process_task(task)
                except Exception:
                    logger.exception(f"Failed quality rating {task['task_id']}")

        # Load all results from disk and compute metrics
        all_ratings = self._load_all_ratings()
        metrics = self._compute_metrics(all_ratings)

        return EvaluationResult(
            method=self.name,
            config={"judge_model": self.llm.model},
            metrics=metrics,
            per_paper_results=all_ratings,
        )

    def _process_task(self, task: dict) -> dict | None:
        """Process a single rating task."""
        result = self._rate_review(
            task["paper"], task["review_text"], task["strategy"]
        )
        if self.on_progress:
            self.on_progress()
        return result

    def _rate_review(self, paper: Paper, review_text: str, strategy: str) -> dict:
        """Get quality score for a single review."""
        prompt = QUALITY_PROMPT.format(
            title=paper.title,
            abstract=paper.abstract,
            paper_content=paper.paper_content,
            review_text=review_text,
        )

        metadata = {
            "langfuse_session_id": self.run_id,
            "langfuse_tags": ["absolute_quality", strategy, paper.conference],
            "paper_id": paper.id,
            "strategy": strategy,
            "task_type": "absolute_quality",
        }

        start_time = time.perf_counter()
        result = self.llm.complete(prompt, metadata=metadata)
        latency_sec = time.perf_counter() - start_time

        parsed = parse_quality_score(result.content)

        rating_data = {
            "paper_id": paper.id,
            "strategy": strategy,
            "score": parsed["score"],
            "subscores": parsed["subscores"],
            "model": self.llm.model,
            "latency_sec": round(latency_sec, 3),
            "total_tokens": result.total_tokens,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        # Save to disk
        if self._quality_dir:
            self._save_rating(paper, strategy, prompt, result.content, rating_data)

        return rating_data

    def _save_rating(
        self, paper: Paper, strategy: str, prompt: str, response: str, data: dict
    ) -> None:
        """Save rating as JSON + debug markdown."""
        task_id = f"{strategy}_{paper.id}"

        # Save compact JSON
        json_path = self._quality_dir / f"{task_id}.json"
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        # Save debug markdown
        debug_dir = self._quality_dir / task_id
        debug_dir.mkdir(parents=True, exist_ok=True)

        with open(debug_dir / "prompt.md", "w") as f:
            f.write(f"# Quality Evaluation: {strategy}\n\n")
            f.write(f"**Paper:** {paper.title} (ID: {paper.id})\n\n---\n\n")
            f.write(prompt)

        with open(debug_dir / "response.md", "w") as f:
            f.write(f"# Quality Response: {strategy}\n\n")
            f.write(f"**Score:** {data['score']}/10\n\n---\n\n")
            f.write(response)

    def _load_all_ratings(self) -> list[dict]:
        """Load all ratings from disk."""
        ratings = []
        if not self._quality_dir:
            return ratings
        for json_file in self._quality_dir.glob("*.json"):
            if json_file.is_dir():
                continue
            try:
                with open(json_file) as f:
                    ratings.append(json.load(f))
            except (json.JSONDecodeError, KeyError):
                continue
        return ratings

    def _compute_metrics(self, ratings: list[dict]) -> dict:
        """Compute aggregate metrics from ratings."""
        # Group by strategy
        by_strategy: dict[str, list[int]] = defaultdict(list)
        subscores_by_strategy: dict[str, dict[str, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )

        for r in ratings:
            by_strategy[r["strategy"]].append(r["score"])
            for sub_name, sub_val in r.get("subscores", {}).items():
                subscores_by_strategy[r["strategy"]][sub_name].append(sub_val)

        # Compute per-strategy stats
        per_strategy = {}
        for strategy, scores in by_strategy.items():
            per_strategy[strategy] = {
                "mean": round(float(np.mean(scores)), 2),
                "std": round(float(np.std(scores)), 2),
                "min": int(min(scores)),
                "max": int(max(scores)),
                "n": len(scores),
            }

        # Compute subscore averages
        subscores = {}
        for strategy, subs in subscores_by_strategy.items():
            subscores[strategy] = {
                name: round(float(np.mean(vals)), 2) for name, vals in subs.items()
            }

        return {"per_strategy": per_strategy, "subscores": subscores}
