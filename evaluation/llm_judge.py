"""LLM-as-Judge evaluator: pairwise comparison of reviews."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from data.schema import GeneratedReview, Paper
from evaluation.base import AbstractEvaluator, EvaluationResult
from llm.client import LLMClient

if TYPE_CHECKING:
    from llm.parallel import ParallelExecutor
    from output.writer import ProgressiveWriter


Verdict = Literal["a", "b", "tie"]


class Comparison(TypedDict):
    """A pairwise comparison result between two strategies for a paper."""

    paper_id: str
    strategy_a: str
    strategy_b: str
    verdict: Verdict

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are an expert scientific reviewer evaluating peer review quality.

## Paper Title
{title}

## Paper Abstract
{abstract}

## Full Paper Content
{paper_content}

---

## Review A
{review_a}

## Review B
{review_b}

## Evaluation Criteria
1. Technical Accuracy: Does the review correctly identify real strengths/weaknesses of the paper?
2. Specificity: Does it provide concrete, actionable feedback with specific references to the paper?
3. Constructiveness: Does it help authors improve their work?
4. Coverage: Does it address novelty, methodology, experiments, and clarity?

Compare the two reviews based on how well they analyze the actual paper content above.
First, provide a brief analysis (2-3 sentences) explaining your reasoning.
Then on the FINAL LINE, output ONLY your verdict as exactly one word: A, B, or TIE

Analysis:"""


def parse_verdict(response: str) -> Verdict:
    """Parse verdict from judge response (expected at end after reasoning).

    Args:
        response: LLM response text

    Returns:
        "a", "b", or "tie"
    """
    # Get last line (where verdict should be after reasoning)
    lines = [l.strip() for l in response.strip().split("\n") if l.strip()]
    last_line = lines[-1].lower() if lines else ""

    # Check last line for verdict
    if last_line in ("a", "b", "tie"):
        return last_line  # type: ignore
    if last_line.endswith(": a") or last_line == "a":
        return "a"
    if last_line.endswith(": b") or last_line == "b":
        return "b"
    if last_line.endswith(": tie") or last_line == "tie":
        return "tie"

    # Search whole response for explicit verdict markers
    response_lower = response.lower()
    
    # Check for explicit verdict statements
    a_patterns = ["verdict: a", "verdict is a", "review a is better", "review a wins",
                  "i prefer review a", "better review: a", "winner: a", "choose a"]
    b_patterns = ["verdict: b", "verdict is b", "review b is better", "review b wins",
                  "i prefer review b", "better review: b", "winner: b", "choose b"]
    tie_patterns = ["verdict: tie", "verdict is tie", "neither is clearly better",
                    "both reviews are", "it's a tie", "roughly equal"]
    
    for pattern in a_patterns:
        if pattern in response_lower:
            return "a"
    for pattern in b_patterns:
        if pattern in response_lower:
            return "b"
    for pattern in tie_patterns:
        if pattern in response_lower:
            return "tie"

    # Look for standalone A, B, or TIE at end of response (last 100 chars)
    tail = response[-100:] if len(response) > 100 else response
    
    # Regex for "**A**", "A.", or standalone "A" at end
    if re.search(r"\*\*A\*\*|\bA[.:]?\s*$", tail):
        return "a"
    if re.search(r"\*\*B\*\*|\bB[.:]?\s*$", tail):
        return "b"
    if re.search(r"\*\*TIE\*\*|\bTIE[.:]?\s*$", tail, re.IGNORECASE):
        return "tie"

    raise ValueError(f"Could not parse verdict from response: {response[-200:]}")


def compute_elo(
    comparisons: list[Comparison], initial: int = 1500, k: int = 32
) -> dict[str, float]:
    """Compute Elo ratings from pairwise comparisons.

    Args:
        comparisons: List of comparison results
        initial: Initial Elo rating
        k: K-factor for Elo updates

    Returns:
        Dict mapping strategy name to Elo rating
    """
    ratings: dict[str, float] = defaultdict(lambda: initial)

    for c in comparisons:
        a, b = c["strategy_a"], c["strategy_b"]
        # Ensure both are initialized
        _ = ratings[a]
        _ = ratings[b]

        # Expected scores
        exp_a = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))

        # Actual scores
        score_a = {"a": 1.0, "b": 0.0, "tie": 0.5}[c["verdict"]]

        # Update ratings
        ratings[a] += k * (score_a - exp_a)
        ratings[b] += k * ((1 - score_a) - (1 - exp_a))

    return dict(ratings)


class JudgeTask(TypedDict):
    """A single judge comparison task."""

    comparison_id: str
    paper: Paper
    strategy_a: str
    strategy_b: str
    review_a: str
    review_b: str
    swapped: bool


class LLMJudgeEvaluator(AbstractEvaluator):
    """Evaluates reviews using LLM-as-judge pairwise comparisons.

    Compares generated reviews against each other and human reviews,
    computing win rates and Elo ratings.
    """

    name = "llm_judge"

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
        stratified_sample: bool = True,
        reference_only: bool = False,
        reference_type: Literal["human", "human_styled"] = "human",
    ):
        """Initialize evaluator.

        Args:
            llm_client: LLM client for judge completions
            include_human: Whether to include human reviews in comparisons
            output_dir: If provided, save judgment logs to output_dir/llm_judge/
            writer: If provided, track progress for resume support
            executor: If provided, run comparisons in parallel
            on_progress: Optional callback to call after each comparison
            run_id: Optional run ID for Langfuse session grouping
            sample_papers: If set, randomly sample this many papers for evaluation
            stratified_sample: If True, balance accepted/rejected in sample
            reference_only: If True, only compare strategies vs reference (not pairwise)
            reference_type: Reference baseline - "human" (raw) or "human_styled"
        """
        self.llm = llm_client
        self.include_human = include_human
        self.output_dir = Path(output_dir) if output_dir else None
        self.writer = writer
        self.executor = executor
        self.on_progress = on_progress
        self.run_id = run_id
        self.sample_papers = sample_papers
        self.stratified_sample = stratified_sample
        self.reference_only = reference_only
        self.reference_type = reference_type
        self._judge_dir: Path | None = None
        # Include reference_type in folder name when using human_styled
        judge_folder = "llm_judge" if reference_type == "human" else f"llm_judge_{reference_type}"
        if self.output_dir:
            self._judge_dir = self.output_dir / judge_folder
            self._judge_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> EvaluationResult:
        """Run pairwise comparisons between all strategies.

        Args:
            papers: Papers with human reviews
            generated_reviews: Strategy name -> list of generated reviews

        Returns:
            EvaluationResult with win rates (reference_only) or Elo ratings (pairwise)
        """
        papers_by_id = {p.id: p for p in papers}
        self._generated_reviews = generated_reviews  # Store for _get_review_text

        # Sample papers if configured
        eval_papers = self._sample_papers(papers) if self.sample_papers else papers
        if self.sample_papers:
            logger.info(f"LLM Judge: sampled {len(eval_papers)}/{len(papers)} papers")

        strategies = list(generated_reviews.keys())
        if self.include_human:
            strategies.append("human")

        # Determine reference for comparison
        reference = self.reference_type  # "human" or "human_styled"

        # Build comparison pairs based on mode
        if self.reference_only:
            # Only compare each strategy vs reference (human or human_styled)
            pairs = [(s, reference) for s in strategies if s not in ("human", "human_styled")]
            logger.info(f"LLM Judge: reference-only mode vs {reference} ({len(pairs)} pairs/paper)")
        else:
            # Full pairwise comparisons
            pairs = [
                (strategies[i], strategies[j])
                for i in range(len(strategies))
                for j in range(i + 1, len(strategies))
            ]

        # Build all comparison tasks
        all_tasks: list[JudgeTask] = []
        for paper in eval_papers:
            for strategy_a, strategy_b in pairs:
                review_a = self._get_review_text(
                    paper.id, strategy_a, generated_reviews, papers_by_id
                )
                review_b = self._get_review_text(
                    paper.id, strategy_b, generated_reviews, papers_by_id
                )
                if not review_a or not review_b:
                    continue

                comparison_id = f"paper_{paper.id}_{strategy_a}_vs_{strategy_b}"

                # Randomize order to avoid position bias
                swapped = random.random() > 0.5
                if swapped:
                    review_a, review_b = review_b, review_a

                all_tasks.append({
                    "comparison_id": comparison_id,
                    "paper": paper,
                    "strategy_a": strategy_a,
                    "strategy_b": strategy_b,
                    "review_a": review_a,
                    "review_b": review_b,
                    "swapped": swapped,
                })

        # Initialize progress tracking
        if self.writer:
            all_ids = [t["comparison_id"] for t in all_tasks]
            self.writer.init_judge_progress(all_ids)
            # Filter to pending tasks
            pending_ids = set(self.writer.get_pending_judge())
            tasks = [t for t in all_tasks if t["comparison_id"] in pending_ids]
            logger.info(f"Judge: {len(tasks)} pending, {len(all_tasks) - len(tasks)} already completed")
        else:
            tasks = all_tasks

        # Run comparisons (parallel or sequential)
        comparisons: list[Comparison] = []

        if self.executor and tasks:
            logger.info(f"Running {len(tasks)} judge comparisons in parallel")
            results = self.executor.map(
                self._process_task,
                tasks,
                get_id=lambda t: t["comparison_id"],
            )
            for task, result in zip(tasks, results):
                if result:
                    comparisons.append(result)
        else:
            for task in tasks:
                try:
                    result = self._process_task(task)
                    if result:
                        comparisons.append(result)
                except Exception as e:
                    logger.exception(f"Failed judge {task['comparison_id']}")
                    if self.writer:
                        self.writer.mark_judge_failed(task["comparison_id"], str(e))

        # Load already-completed comparisons from disk
        if self._judge_dir:
            comparisons.extend(self._load_completed_comparisons())

        win_rates = self._compute_win_rates(comparisons)

        # For reference_only mode, use win_rate vs reference as primary metric
        # Elo doesn't make sense when only comparing against a single baseline
        if self.reference_only:
            # Extract win rates vs reference into a simple dict
            ref_key = f"vs_{self.reference_type}"
            win_vs_ref = {
                strategy: rates.get(ref_key, 0.0)
                for strategy, rates in win_rates.items()
                if strategy not in ("human", "human_styled")
            }
            metrics = {
                "win_rate_vs_reference": win_vs_ref,
                "reference_type": self.reference_type,
                "win_rates": win_rates,  # Keep full win_rates for debugging
            }
        else:
            elo_ratings = compute_elo(comparisons)
            metrics = {
                "win_rates": win_rates,
                "elo_ratings": elo_ratings,
            }

        return EvaluationResult(
            method=self.name,
            config={"judge_model": self.llm.model, "reference_type": self.reference_type},
            metrics=metrics,
            per_paper_results=comparisons,
        )

    def _process_task(self, task: JudgeTask) -> Comparison | None:
        """Process a single judge task."""
        paper = task["paper"]
        strategy_a = task["strategy_a"]
        strategy_b = task["strategy_b"]

        # Get presented order (after swap)
        if task["swapped"]:
            presented_a, presented_b = strategy_b, strategy_a
        else:
            presented_a, presented_b = strategy_a, strategy_b

        verdict = self._judge(
            paper, task["review_a"], task["review_b"], presented_a, presented_b, self.run_id
        )

        # Correct verdict for swap (back to original strategy order)
        if task["swapped"]:
            if verdict == "a":
                verdict = "b"
            elif verdict == "b":
                verdict = "a"

        # Mark completed and notify progress
        if self.writer:
            self.writer.mark_judge_completed(task["comparison_id"])
        if self.on_progress:
            self.on_progress()

        return {
            "paper_id": paper.id,
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "verdict": verdict,
        }

    def _load_completed_comparisons(self) -> list[Comparison]:
        """Load comparisons from saved JSON files."""
        comparisons: list[Comparison] = []
        if not self._judge_dir:
            return comparisons

        for json_file in self._judge_dir.glob("paper_*.json"):
            # Skip if it's a directory (the debug folders)
            if json_file.is_dir():
                continue
            try:
                with open(json_file) as f:
                    data = json.load(f)
                comparisons.append({
                    "paper_id": data["paper_id"],
                    "strategy_a": data["strategy_a"],
                    "strategy_b": data["strategy_b"],
                    "verdict": data["verdict"],
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return comparisons

    def _get_review_text(
        self,
        paper_id: str,
        strategy: str,
        generated_reviews: dict[str, list[GeneratedReview]],
        papers_by_id: dict[str, Paper],
    ) -> str | None:
        """Get review text for a strategy.

        Args:
            paper_id: Paper ID
            strategy: Strategy name (or "human" / "human_styled")
            generated_reviews: Generated reviews by strategy
            papers_by_id: Papers lookup

        Returns:
            Review text or None
        """
        if strategy == "human":
            paper = papers_by_id.get(paper_id)
            if paper and paper.reviews:
                # Use first human review
                return paper.reviews[0].review_text
            return None

        if strategy == "human_styled":
            # human_styled is stored in generated_reviews
            styled_reviews = generated_reviews.get("human_styled", [])
            for review in styled_reviews:
                if review.paper_id == paper_id:
                    return review.review_text
            return None

        reviews = generated_reviews.get(strategy, [])
        for review in reviews:
            if review.paper_id == paper_id:
                return review.review_text
        return None

    def _judge(
        self,
        paper: Paper,
        review_a: str,
        review_b: str,
        strategy_a: str,
        strategy_b: str,
        run_id: str | None = None,
    ) -> Verdict:
        """Judge which review is better.

        Args:
            paper: Paper being reviewed
            review_a: First review text
            review_b: Second review text
            strategy_a: Name of strategy A (for logging)
            strategy_b: Name of strategy B (for logging)
            run_id: Optional run ID for grouping traces

        Returns:
            "a", "b", or "tie"
        """
        prompt = JUDGE_PROMPT.format(
            title=paper.title,
            abstract=paper.abstract,
            paper_content=paper.paper_content,
            review_a=review_a,
            review_b=review_b,
        )

        # Metadata for Langfuse tracing
        metadata = {
            "langfuse_session_id": run_id,
            "langfuse_tags": ["llm_judge", strategy_a, strategy_b, paper.conference],
            "paper_id": paper.id,
            "paper_title": paper.title[:100],
            "conference": paper.conference,
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "task_type": "pairwise_comparison",
        }

        start_time = time.perf_counter()
        result = self.llm.complete(prompt, metadata=metadata)
        latency_sec = time.perf_counter() - start_time
        verdict = parse_verdict(result.content)

        # Save judgment log if output_dir is set
        if self._judge_dir:
            self._save_judgment(
                paper, strategy_a, strategy_b, prompt, result.content, verdict,
                model=self.llm.model,
                reasoning_effort=self.llm.reasoning_effort,
                latency_sec=latency_sec,
                total_tokens=result.total_tokens,
            )

        return verdict

    def _save_judgment(
        self,
        paper: Paper,
        strategy_a: str,
        strategy_b: str,
        prompt: str,
        response: str,
        verdict: Verdict,
        model: str,
        reasoning_effort: str | None,
        latency_sec: float,
        total_tokens: int,
    ) -> None:
        """Save judgment as JSON + markdown files in subfolder."""
        base_name = f"paper_{paper.id}_{strategy_a}_vs_{strategy_b}"

        # Save compact JSON (no prompt/response text)
        json_path = self._judge_dir / f"{base_name}.json"
        data = {
            "paper_id": paper.id,
            "paper_title": paper.title,
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "verdict": verdict,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "latency_sec": round(latency_sec, 3),
            "total_tokens": total_tokens,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        # Save prompt and response as markdown in subfolder
        debug_dir = self._judge_dir / base_name
        debug_dir.mkdir(parents=True, exist_ok=True)

        prompt_md = debug_dir / "prompt.md"
        with open(prompt_md, "w") as f:
            f.write(f"# Judge Prompt: {strategy_a} vs {strategy_b}\n\n")
            f.write(f"**Paper:** {paper.title} (ID: {paper.id})\n\n")
            f.write("---\n\n")
            f.write(prompt)

        response_md = debug_dir / "response.md"
        with open(response_md, "w") as f:
            f.write(f"# Judge Response: {strategy_a} vs {strategy_b}\n\n")
            f.write(f"**Verdict:** {verdict.upper()}\n\n")
            f.write("---\n\n")
            f.write(response)

    def _compute_win_rates(
        self, comparisons: list[Comparison]
    ) -> dict[str, dict[str, float]]:
        """Compute win rates from comparisons.

        Args:
            comparisons: List of comparison results

        Returns:
            Nested dict: strategy -> opponent -> win rate
        """
        # Count wins/losses per matchup
        matchups: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: {"wins": 0, "losses": 0}
        )

        for c in comparisons:
            a, b, verdict = c["strategy_a"], c["strategy_b"], c["verdict"]
            if verdict == "a":
                matchups[(a, b)]["wins"] += 1
                matchups[(b, a)]["losses"] += 1
            elif verdict == "b":
                matchups[(a, b)]["losses"] += 1
                matchups[(b, a)]["wins"] += 1
            # Ties don't count

        # Compute win rates
        win_rates: dict[str, dict[str, float]] = defaultdict(dict)
        for (strategy, opponent), counts in matchups.items():
            total = counts["wins"] + counts["losses"]
            if total > 0:
                win_rates[strategy][f"vs_{opponent}"] = counts["wins"] / total

        return dict(win_rates)

    def _sample_papers(self, papers: list[Paper]) -> list[Paper]:
        """Sample papers for evaluation, optionally stratified by decision.

        Args:
            papers: Full list of papers

        Returns:
            Sampled subset of papers
        """
        n = min(self.sample_papers, len(papers))

        if not self.stratified_sample:
            return random.sample(papers, n)

        # Stratified sampling: balance accepted/rejected
        accepted = [p for p in papers if p.decision == "accepted"]
        rejected = [p for p in papers if p.decision == "rejected"]

        # Allocate half to each, adjusting if one group is too small
        n_accepted = min(len(accepted), n // 2)
        n_rejected = min(len(rejected), n - n_accepted)
        n_accepted = min(len(accepted), n - n_rejected)  # Rebalance

        sampled = random.sample(accepted, n_accepted) + random.sample(rejected, n_rejected)
        random.shuffle(sampled)
        logger.info(f"Stratified sample: {n_accepted} accepted, {n_rejected} rejected")
        return sampled

