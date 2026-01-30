#!/usr/bin/env python3
"""Recompute Elo ratings using human_styled reviews as the reference baseline.

This script loads existing generated reviews and runs LLM judge comparisons
against human_styled reviews (instead of raw human reviews).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load .env file from project root
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from data.dataset import load_dataset
from evaluation.llm_judge import (
    JUDGE_PROMPT,
    Comparison,
    JudgeTask,
    Verdict,
    compute_elo,
    parse_verdict,
)
from llm.client import LLMClient

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_reviews_from_dir(reviews_dir: Path) -> dict[str, dict[str, dict]]:
    """Load all reviews from output directory."""
    reviews: dict[str, dict[str, dict]] = {}
    for strategy_dir in reviews_dir.iterdir():
        if not strategy_dir.is_dir():
            continue
        strategy = strategy_dir.name
        reviews[strategy] = {}
        for json_file in strategy_dir.glob("paper_*.json"):
            with open(json_file) as f:
                data = json.load(f)
            paper_id = data["paper_id"]
            reviews[strategy][paper_id] = data
    return reviews


def get_review_text(paper_id: str, strategy: str, reviews: dict) -> str | None:
    """Get review text for a strategy and paper."""
    strategy_reviews = reviews.get(strategy, {})
    review = strategy_reviews.get(paper_id)
    return review["review_text"] if review else None


def run_judge_with_backoff(
    llm: LLMClient,
    prompt: str,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> tuple[str, int]:
    """Run LLM completion with exponential backoff on rate limits."""
    for attempt in range(max_retries):
        try:
            result = llm.complete(prompt)
            return result.content, result.total_tokens
        except Exception as e:
            error_str = str(e).lower()
            if "rate" in error_str or "429" in error_str or "overloaded" in error_str:
                delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(f"Rate limit hit, waiting {delay:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(delay)
            else:
                raise
    raise Exception(f"Max retries ({max_retries}) exceeded")


def run_judge_comparison(
    llm: LLMClient,
    paper_id: str,
    paper_title: str,
    paper_abstract: str,
    paper_content: str,
    review_a: str,
    review_b: str,
    strategy_a: str,
    strategy_b: str,
    output_dir: Path | None = None,
) -> Verdict:
    """Run a single judge comparison with smart backoff."""
    prompt = JUDGE_PROMPT.format(
        title=paper_title,
        abstract=paper_abstract,
        paper_content=paper_content,
        review_a=review_a,
        review_b=review_b,
    )

    response, total_tokens = run_judge_with_backoff(llm, prompt)
    verdict = parse_verdict(response)

    # Save judgment if output_dir provided
    if output_dir:
        base_name = f"paper_{paper_id}_{strategy_a}_vs_{strategy_b}"
        
        # Save compact JSON
        json_path = output_dir / f"{base_name}.json"
        data = {
            "paper_id": paper_id,
            "paper_title": paper_title,
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "verdict": verdict,
            "model": llm.model,
            "total_tokens": total_tokens,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        # Save prompt and response as markdown
        debug_dir = output_dir / base_name
        debug_dir.mkdir(parents=True, exist_ok=True)

        prompt_md = debug_dir / "prompt.md"
        with open(prompt_md, "w") as f:
            f.write(f"# Judge Prompt: {strategy_a} vs {strategy_b}\n\n")
            f.write(f"**Paper:** {paper_title} (ID: {paper_id})\n\n")
            f.write("---\n\n")
            f.write(prompt)

        response_md = debug_dir / "response.md"
        with open(response_md, "w") as f:
            f.write(f"# Judge Response: {strategy_a} vs {strategy_b}\n\n")
            f.write(f"**Verdict:** {verdict.upper()}\n\n")
            f.write("---\n\n")
            f.write(response)

    return verdict


def load_completed_comparisons(judge_dir: Path) -> list[Comparison]:
    """Load already-completed comparisons from disk."""
    comparisons = []
    for json_file in judge_dir.glob("paper_*.json"):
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


def main():
    parser = argparse.ArgumentParser(
        description="Recompute Elo ratings using human_styled as reference"
    )
    parser.add_argument(
        "-i", "--input-dir", type=Path, required=True,
        help="Input directory with existing run results",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, required=True,
        help="Output directory for new results",
    )
    parser.add_argument(
        "-c", "--config", type=Path,
        help="Config file (uses input dir config if not specified)",
    )
    parser.add_argument(
        "-n", "--sample-papers", type=int, default=20,
        help="Number of papers to sample for evaluation",
    )
    parser.add_argument(
        "--concurrency", type=int, default=5,
        help="Number of concurrent requests (default: 5)",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    # Load config
    config_path = args.config or input_dir / "config.yaml"
    if not config_path.exists():
        config_path = input_dir / "config.json"

    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f) if config_path.suffix == ".yaml" else json.load(f)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    judge_dir = output_dir / "llm_judge_vs_styled"
    judge_dir.mkdir(parents=True, exist_ok=True)

    # Save config copy
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Load reviews
    reviews_dir = input_dir / "reviews"
    logger.info(f"Loading reviews from {reviews_dir}")
    reviews = load_reviews_from_dir(reviews_dir)

    strategies = [s for s in reviews.keys() if s not in ("human_styled", "gt")]
    logger.info(f"Found strategies: {strategies}")

    if "human_styled" not in reviews:
        logger.error("human_styled reviews not found in input directory")
        return 1

    # Load papers for context
    papers = load_dataset(config["data"])
    papers_by_id = {p.id: p for p in papers}
    logger.info(f"Loaded {len(papers)} papers")

    # Sample papers (use seed for reproducibility across runs)
    random.seed(42)
    paper_ids = list(reviews["human_styled"].keys())
    if args.sample_papers and args.sample_papers < len(paper_ids):
        accepted_ids = [pid for pid in paper_ids if papers_by_id.get(pid) and papers_by_id[pid].decision == "accepted"]
        rejected_ids = [pid for pid in paper_ids if papers_by_id.get(pid) and papers_by_id[pid].decision == "rejected"]
        n = args.sample_papers
        n_accepted = min(len(accepted_ids), n // 2)
        n_rejected = min(len(rejected_ids), n - n_accepted)
        n_accepted = min(len(accepted_ids), n - n_rejected)
        sampled_ids = random.sample(accepted_ids, n_accepted) + random.sample(rejected_ids, n_rejected)
        random.shuffle(sampled_ids)
        logger.info(f"Sampled {len(sampled_ids)} papers ({n_accepted} accepted, {n_rejected} rejected)")
    else:
        sampled_ids = paper_ids
        logger.info(f"Using all {len(sampled_ids)} papers")

    # Load already-completed comparisons
    completed = load_completed_comparisons(judge_dir)
    completed_keys = {(c["paper_id"], c["strategy_a"], c["strategy_b"]) for c in completed}
    logger.info(f"Found {len(completed)} already-completed comparisons")

    # Set up LLM client for judging
    eval_config = None
    for method in config.get("evaluation", {}).get("methods", []):
        if method.get("name") == "llm_judge":
            eval_config = method
            break

    if not eval_config:
        logger.error("No llm_judge config found")
        return 1

    judge_llm = LLMClient(
        provider=eval_config.get("judge_provider", "anthropic"),
        model=eval_config.get("judge_model", "claude-haiku-4-5-20251001"),
        temperature=0.0,
    )
    logger.info(f"Using judge model: {judge_llm.model}")

    # Build comparison tasks: each strategy vs human_styled
    tasks: list[JudgeTask] = []
    for paper_id in sampled_ids:
        paper = papers_by_id.get(paper_id)
        if not paper:
            continue

        human_styled_review = get_review_text(paper_id, "human_styled", reviews)
        if not human_styled_review:
            continue

        for strategy in strategies:
            gen_review = get_review_text(paper_id, strategy, reviews)
            if not gen_review:
                continue

            # Skip if already completed
            if (paper_id, strategy, "human_styled") in completed_keys:
                continue

            # Randomize order to avoid position bias
            swapped = random.random() > 0.5
            if swapped:
                review_a, review_b = human_styled_review, gen_review
            else:
                review_a, review_b = gen_review, human_styled_review

            tasks.append({
                "comparison_id": f"paper_{paper_id}_{strategy}_vs_human_styled",
                "paper": paper,
                "strategy_a": strategy,
                "strategy_b": "human_styled",
                "review_a": review_a,
                "review_b": review_b,
                "swapped": swapped,
            })

    logger.info(f"Running {len(tasks)} new comparisons (concurrency={args.concurrency})")

    # Process tasks with smart rate limiting
    comparisons: list[Comparison] = list(completed)  # Start with completed
    
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm

    def process_task(task: JudgeTask) -> Comparison | None:
        paper = task["paper"]
        strategy_a = task["strategy_a"]
        strategy_b = task["strategy_b"]

        try:
            verdict = run_judge_comparison(
                llm=judge_llm,
                paper_id=paper.id,
                paper_title=paper.title,
                paper_abstract=paper.abstract,
                paper_content=paper.paper_content,
                review_a=task["review_a"],
                review_b=task["review_b"],
                strategy_a=strategy_a if not task["swapped"] else strategy_b,
                strategy_b=strategy_b if not task["swapped"] else strategy_a,
                output_dir=judge_dir,
            )

            # Correct verdict for swap
            if task["swapped"]:
                verdict = {"a": "b", "b": "a", "tie": "tie"}[verdict]

            return {
                "paper_id": paper.id,
                "strategy_a": strategy_a,
                "strategy_b": strategy_b,
                "verdict": verdict,
            }
        except Exception:
            logger.exception(f"Failed: {task['comparison_id']}")
            return None

    if tasks:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(process_task, task): task for task in tasks}
            with tqdm(total=len(tasks), desc="Judging") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        comparisons.append(result)
                    pbar.update(1)

    # Compute Elo ratings
    elo_ratings = compute_elo(comparisons)

    # Compute win rates vs human_styled
    win_rates: dict[str, float] = {}
    for strategy in strategies:
        strategy_comparisons = [c for c in comparisons if c["strategy_a"] == strategy]
        wins = sum(1 for c in strategy_comparisons if c["verdict"] == "a")
        total = len(strategy_comparisons)
        win_rates[strategy] = wins / total if total > 0 else 0.0

    # Save results
    results = {
        "reference": "human_styled",
        "sample_papers": len(sampled_ids),
        "total_comparisons": len(comparisons),
        "elo_ratings": elo_ratings,
        "win_rates_vs_human_styled": win_rates,
        "per_paper_results": comparisons,
    }

    results_path = output_dir / "elo_vs_styled_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {results_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Elo Ratings (vs human_styled reference)")
    print("=" * 60)
    sorted_elo = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)
    for strategy, elo in sorted_elo:
        win_rate = win_rates.get(strategy, 0.0)
        print(f"  {strategy:25s}: Elo={elo:7.1f}  WinRate={win_rate:.1%}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
