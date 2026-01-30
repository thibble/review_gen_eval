"""Main entry point for review generation evaluation."""

import argparse
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from data.dataset import load_dataset
from data.schema import Paper
from evaluation.llm_judge import LLMJudgeEvaluator
from evaluation.rating_alignment import RatingAlignmentEvaluator
from inference import get_strategy
from llm.client import LLMClient
from llm.parallel import ParallelConfig, ParallelExecutor
from llm.tracer import LLMTracer
from output.visualize import generate_all_visualizations
from output.writer import ProgressiveWriter

logger = logging.getLogger(__name__)
console = Console()


def setup_logging(output_dir: Path | None = None, file_only: bool = False):
    """Configure logging with optional file output.
    
    Args:
        output_dir: If provided, logs are written to output_dir/logs.txt
        file_only: If True, logs go only to file (no console output)
    """
    handlers = []
    
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(output_dir / "logs.txt", mode="a")
        handlers.append(file_handler)
    
    # Add console handler only if not file_only mode
    if not file_only or not output_dir:
        handlers.append(logging.StreamHandler())
    
    logging.basicConfig(
        format="[%(asctime)s] p%(process)s {%(filename)s:%(lineno)d} %(levelname)s - %(message)s",
        datefmt="%m-%d %H:%M:%S",
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )
    # Suppress verbose HTTP request logging from httpx (used by OpenAI client)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def build_progress_table(progress_data: dict, folder_name: str) -> Table:
    """Build a Rich Table showing progress status."""
    table = Table(title=f"📊 Progress: {folder_name}", expand=True)
    table.add_column("Strategy", style="cyan", no_wrap=True, min_width=22)
    table.add_column("Progress", justify="center", width=22)
    table.add_column("Done", justify="right", style="green", width=5)
    table.add_column("Fail", justify="right", style="red", width=5)
    table.add_column("Left", justify="right", style="yellow", width=5)
    table.add_column("%", justify="right", style="bold", width=5)
    
    strategies = progress_data.get("strategies", {})
    for name, data in strategies.items():
        completed = len(data.get("completed", []))
        failed = len(data.get("failed", []))
        pending = len(data.get("pending", []))
        total = completed + failed + pending
        pct = (completed / total * 100) if total > 0 else 0
        
        # Progress bar
        bar_width = 20
        filled = int(bar_width * completed / total) if total > 0 else 0
        failed_blocks = int(bar_width * failed / total) if total > 0 else 0
        bar = "█" * filled + "▓" * failed_blocks + "░" * (bar_width - filled - failed_blocks)
        
        status = "✅" if pending == 0 and failed == 0 else ("⚠️" if failed > 0 else "🔄")
        table.add_row(
            f"{status} {name}",
            f"[green]{bar}[/green]",
            str(completed),
            str(failed) if failed > 0 else "-",
            str(pending) if pending > 0 else "-",
            f"{pct:.0f}%",
        )
    
    # Judge progress
    judge = progress_data.get("judge")
    if judge:
        table.add_section()
        completed = len(judge.get("completed", []))
        failed = len(judge.get("failed", []))
        pending = len(judge.get("pending", []))
        total = completed + failed + pending
        pct = (completed / total * 100) if total > 0 else 0
        
        bar_width = 20
        filled = int(bar_width * completed / total) if total > 0 else 0
        failed_blocks = int(bar_width * failed / total) if total > 0 else 0
        bar = "█" * filled + "▓" * failed_blocks + "░" * (bar_width - filled - failed_blocks)
        
        status = "✅" if pending == 0 and failed == 0 else ("⚠️" if failed > 0 else "🔄")
        table.add_row(
            f"{status} [bold]llm_judge[/bold]",
            f"[magenta]{bar}[/magenta]",
            str(completed),
            str(failed) if failed > 0 else "-",
            str(pending) if pending > 0 else "-",
            f"{pct:.0f}%",
        )
    
    return table


def build_progress_header(progress_data: dict) -> str:
    """Build header text with run metadata."""
    run_id = progress_data.get("run_id", "unknown")
    config = progress_data.get("config", "unknown")
    total = progress_data.get("total_papers", 0)
    started = progress_data.get("started_at", "")[:19].replace("T", " ")
    updated = progress_data.get("last_updated", "")[:19].replace("T", " ")
    
    return (
        f"[bold]Run:[/bold] {run_id}  "
        f"[bold]Config:[/bold] {config}  "
        f"[bold]Papers:[/bold] {total}\n"
        f"[dim]Started: {started} | Last update: {updated}[/dim]"
    )


def slugify(text: str) -> str:
    """Convert text to URL-friendly slug."""
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[-\s]+", "_", text)
    return text.strip("_")


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_evaluation(
    config: dict,
    papers: list[Paper] | None = None,
    llm_client: LLMClient | None = None,
    config_path: str | None = None,
    resume_from: str | None = None,
    live: Live | None = None,
    verbose: bool = False,
) -> dict:
    """Run the full evaluation pipeline.

    Args:
        config: Configuration dictionary
        papers: Optional list of papers (for testing)
        llm_client: Optional LLM client (for testing/mocking)
        config_path: Optional path to config file (for naming run folder)
        resume_from: Optional path to existing output folder to resume from
        live: Optional Rich Live context for progress display
        verbose: If True, save logs to logs.txt in output folder

    Returns:
        Dictionary of evaluation results
    """
    # Throttle display updates to avoid visual artifacts during parallel execution
    _last_refresh = [0.0]  # Use list for mutability in nested function
    
    def refresh_display(writer: ProgressiveWriter, folder_name: str, force: bool = False):
        """Refresh the Rich Live display with current progress (throttled)."""
        if not live:
            return
        
        now = time.time()
        # Only refresh at most once per 0.5 seconds unless forced
        if not force and (now - _last_refresh[0]) < 0.5:
            return
        _last_refresh[0] = now
        
        progress_data = writer.get_progress_data()
        table = build_progress_table(progress_data, folder_name)
        header = build_progress_header(progress_data)
        live.update(Panel(table, subtitle=header, border_style="blue"))
    if resume_from:
        # Resume from existing folder
        output_dir = Path(resume_from)
        if not output_dir.exists():
            raise ValueError(f"Resume folder does not exist: {resume_from}")
        # Extract run_id from folder name (last part after underscore)
        run_id = output_dir.name.split("_")[-1]
        logger.info(f"Resuming from {output_dir}")
    else:
        # Create new run folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if config_path:
            config_name = Path(config_path).stem
        else:
            config_name = "run"
        run_folder = f"{slugify(config_name)}_{timestamp}"

        base_output_dir = Path(config["output"]["dir"])
        output_dir = base_output_dir / run_folder
        run_id = timestamp

        # Create output directory and save config
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "config.yaml", "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        logger.info(f"Saved config to {output_dir}")

    folder_name = output_dir.name

    # When live display is active, redirect logs to file to avoid jitter
    # Use file_only=True unless verbose flag is set (then logs go to both)
    if live:
        setup_logging(output_dir=output_dir, file_only=not verbose)

    # Load papers from PeerRead dataset
    if papers is None:
        papers = load_dataset(config["data"])
        logger.info(f"Loaded {len(papers)} papers from dataset")

    paper_ids = [p.id for p in papers]
    strategies = config["inference"]["strategies"]

    # Initialize Langfuse for observability (if enabled and keys are set)
    langfuse_handler = None
    observability_config = config.get("observability", {})
    if observability_config.get("langfuse", {}).get("enabled", False):
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse
                from langfuse.langchain import CallbackHandler

                # Initialize Langfuse client (uses env vars for keys)
                Langfuse()
                langfuse_handler = CallbackHandler()
                logger.info("Langfuse observability enabled")
            except ImportError:
                logger.warning("Langfuse not installed. Run: pip install langfuse")
        else:
            logger.warning("Langfuse enabled but LANGFUSE_PUBLIC_KEY/SECRET_KEY not set")

    # Build callbacks list for LLM client
    callbacks = [langfuse_handler] if langfuse_handler else None

    # Initialize components
    if llm_client is None:
        llm_client = LLMClient(
            provider=config["llm"]["provider"],
            model=config["llm"]["model"],
            temperature=config["llm"]["temperature"],
            reasoning_effort=config["llm"].get("reasoning_effort"),
            callbacks=callbacks,
        )

    tracer = LLMTracer(
        output_dir=output_dir,
        run_id=run_id,
        enabled=config.get("debug", {}).get("enabled", False),
    )

    writer = ProgressiveWriter(output_dir, run_id, config_path or "config.yaml")
    writer.init_progress(paper_ids, strategies)

    # Initial display render
    refresh_display(writer, folder_name, force=True)

    # Save ground truth human reviews for comparison
    writer.save_ground_truth(papers)

    # Debug settings
    debug_config = config.get("debug", {})
    include_prompt_in_debug = debug_config.get("log_prompts", False)

    # Set up parallel executor
    parallel_config = config.get("parallel", {})
    executor = ParallelExecutor(
        ParallelConfig(
            enabled=parallel_config.get("enabled", True),
            max_concurrent=parallel_config.get("max_concurrent", 5),
            rate_limit_rpm=parallel_config.get("rate_limit_rpm", 60),
            retry_attempts=parallel_config.get("retry_attempts", 3),
            retry_delay_sec=parallel_config.get("retry_delay_sec", 5),
        )
    )


    # Get separator style from config (markdown or xml)
    separator_style = config["inference"].get("separator_style", "markdown")

    # Generate reviews for each strategy
    generated_reviews = {}
    for strategy_name in strategies:
        logger.info(f"Running strategy: {strategy_name}")

        strategy = get_strategy(strategy_name, llm_client, tracer, separator_style)

        # Filter to pending papers (for resume)
        if config["output"].get("resume", True):
            pending_ids = set(writer.get_pending(strategy_name))
            papers_to_process = [p for p in papers if p.id in pending_ids]
        else:
            papers_to_process = papers

        if not papers_to_process:
            logger.info(f"No pending papers for {strategy_name}, skipping")
            generated_reviews[strategy_name] = writer.load_completed_reviews(strategy_name)
            continue

        # Process papers - parallel or sequential based on config
        def process_paper(paper: Paper):
            """Generate review for a single paper."""
            review = strategy.generate_review(
                paper, include_prompt_in_debug=include_prompt_in_debug, run_id=run_id
            )
            writer.save_review(review)
            refresh_display(writer, folder_name)
            return review

        if parallel_config.get("enabled", True):
            logger.info(
                f"Processing {len(papers_to_process)} papers in parallel "
                f"(max_concurrent={parallel_config.get('max_concurrent', 5)})"
            )
            results = executor.map(
                process_paper,
                papers_to_process,
                get_id=lambda p: p.id,
            )
            # Handle failures
            for paper, result in zip(papers_to_process, results):
                if result is None:
                    writer.mark_failed(strategy_name, paper.id, "Parallel execution failed")
            refresh_display(writer, folder_name, force=True)  # Force after strategy completes
        else:
            # Sequential processing
            for paper in papers_to_process:
                try:
                    process_paper(paper)
                except Exception as e:
                    logger.exception(f"Failed to process {paper.id}")
                    writer.mark_failed(strategy_name, paper.id, str(e))
                    refresh_display(writer, folder_name)

        # Load all completed reviews (including from previous runs)
        generated_reviews[strategy_name] = writer.load_completed_reviews(strategy_name)

    # Style transfer: rewrite human reviews to match generated style
    if config["inference"].get("style_human_reviews", False):
        from inference.style_transfer import get_style_exemplars, rewrite_human_review

        logger.info("Running style transfer on human reviews...")

        # Get 2 random generated reviews as style exemplars
        exemplars = get_style_exemplars(generated_reviews, n_exemplars=2)

        # Initialize progress for human_styled strategy
        styled_strategy = "human_styled"
        writer.add_strategy(styled_strategy, [p.id for p in papers])

        # Filter to pending papers (for resume)
        if config["output"].get("resume", True):
            pending_ids = set(writer.get_pending(styled_strategy))
            papers_to_style = [p for p in papers if p.id in pending_ids]
        else:
            papers_to_style = papers

        if papers_to_style:
            def style_paper(paper: Paper):
                """Style transfer for a single paper's human review."""
                if not paper.reviews:
                    return None
                human_review = paper.reviews[0]
                styled = rewrite_human_review(
                    llm_client=llm_client,
                    paper=paper,
                    human_review_text=human_review.review_text,
                    human_rating=human_review.recommendation,
                    example_reviews=exemplars,
                    run_id=run_id,
                )
                writer.save_review(styled)
                refresh_display(writer, folder_name)
                return styled

            if parallel_config.get("enabled", True):
                logger.info(f"Styling {len(papers_to_style)} human reviews in parallel")
                results = executor.map(
                    style_paper,
                    papers_to_style,
                    get_id=lambda p: p.id,
                )
                for paper, result in zip(papers_to_style, results):
                    if result is None and paper.reviews:
                        writer.mark_failed(styled_strategy, paper.id, "Style transfer failed")
            else:
                for paper in papers_to_style:
                    try:
                        style_paper(paper)
                    except Exception as e:
                        logger.exception(f"Failed to style {paper.id}")
                        writer.mark_failed(styled_strategy, paper.id, str(e))

        # Load styled reviews
        generated_reviews[styled_strategy] = writer.load_completed_reviews(styled_strategy)
        logger.info(f"Styled {len(generated_reviews[styled_strategy])} human reviews")

    # Run evaluations
    results = {}

    for eval_config in config["evaluation"]["methods"]:
        if not eval_config.get("enabled", True):
            continue

        eval_name = eval_config["name"]
        logger.info(f"Running evaluation: {eval_name}")

        if eval_name == "rating_alignment":
            evaluator = RatingAlignmentEvaluator()
            result = evaluator.evaluate(papers, generated_reviews)
            results[eval_name] = result.to_dict()

        elif eval_name == "llm_judge":
            # Judge can have its own provider/model to avoid self-bias
            # (e.g., use Claude for judging when GPT is used for generation)
            judge_provider = eval_config.get("judge_provider", config["llm"]["provider"])
            judge_model = eval_config.get("judge_model", config["llm"]["model"])
            judge_reasoning = eval_config.get(
                "judge_reasoning_effort", config["llm"].get("reasoning_effort")
            )
            reference_type = eval_config.get("reference_type", "human")
            logger.info(f"LLM Judge using {judge_provider}/{judge_model} vs {reference_type}")
            judge_client = LLMClient(
                provider=judge_provider,
                model=judge_model,
                temperature=0.0,
                reasoning_effort=judge_reasoning,
                callbacks=callbacks,
            )
            evaluator = LLMJudgeEvaluator(
                llm_client=judge_client,
                include_human=config["inference"].get("include_human_baseline", True),
                output_dir=output_dir,
                writer=writer,
                executor=executor if parallel_config.get("enabled", True) else None,
                on_progress=lambda: refresh_display(writer, folder_name),
                run_id=run_id,
                sample_papers=eval_config.get("sample_papers"),
                stratified_sample=eval_config.get("stratified_sample", True),
                reference_only=eval_config.get("reference_only", False),
                reference_type=reference_type,
            )
            result = evaluator.evaluate(papers, generated_reviews)
            # Use unique key when comparing against different references
            result_key = eval_name if reference_type == "human" else f"{eval_name}_{reference_type}"
            results[result_key] = result.to_dict()

        elif eval_name == "absolute_quality":
            from evaluation.absolute_quality import AbsoluteQualityEvaluator

            judge_provider = eval_config.get("judge_provider", config["llm"]["provider"])
            judge_model = eval_config.get("judge_model", config["llm"]["model"])
            logger.info(f"Absolute Quality using {judge_provider}/{judge_model}")
            judge_client = LLMClient(
                provider=judge_provider,
                model=judge_model,
                temperature=0.0,
                callbacks=callbacks,
            )
            evaluator = AbsoluteQualityEvaluator(
                llm_client=judge_client,
                include_human=config["inference"].get("include_human_baseline", True),
                output_dir=output_dir,
                executor=executor if parallel_config.get("enabled", True) else None,
                on_progress=lambda: refresh_display(writer, folder_name),
                run_id=run_id,
                sample_papers=eval_config.get("sample_papers"),
            )
            result = evaluator.evaluate(papers, generated_reviews)
            results[eval_name] = result.to_dict()

        elif eval_name == "embedding_similarity":
            from evaluation.embedding_similarity import EmbeddingSimilarityEvaluator

            reference_type = eval_config.get("reference_type", "human")
            embedding_model = eval_config.get("embedding_model", "text-embedding-3-small")
            save_embeddings = eval_config.get("save_embeddings", True)
            logger.info(f"Embedding Similarity vs {reference_type} using {embedding_model}")
            evaluator = EmbeddingSimilarityEvaluator(
                reference_type=reference_type,
                embedding_model=embedding_model,
                output_dir=output_dir,
                save_embeddings=save_embeddings,
            )
            result = evaluator.evaluate(papers, generated_reviews)
            # Store with reference_type suffix to distinguish the two variants
            results[f"{eval_name}_{reference_type}"] = result.to_dict()

    # Save results
    writer.save_results(results, "evaluation_results.json")

    # Generate visualizations
    results_path = output_dir / "results" / "evaluation_results.json"
    if results_path.exists():
        logger.info("Generating visualizations...")
        figures = generate_all_visualizations(results_path)
        logger.info(f"Generated {len(figures)} figures")

    return results


def main():
    """Main entry point."""
    load_dotenv()
    setup_logging()  # Basic console logging until output_dir is known

    parser = argparse.ArgumentParser(description="Review Generation Evaluation")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (overrides config)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        help="Max concurrent API calls (overrides config)",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Disable parallelization",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing progress and start fresh",
    )
    parser.add_argument(
        "-r",
        "--resume-from",
        type=str,
        help="Resume from existing output folder (e.g., outputs/default_20251206_182826)",
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Enable Langfuse observability (requires LANGFUSE_PUBLIC_KEY/SECRET_KEY in .env)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show logs on console (logs always saved to logs.txt in output folder)",
    )

    args = parser.parse_args()

    # Load config from resume folder or from --config
    if args.resume_from:
        resume_config = Path(args.resume_from) / "config.yaml"
        if resume_config.exists():
            config = load_config(str(resume_config))
            logger.info(f"Loaded config from {resume_config}")
        else:
            config = load_config(args.config)
            logger.warning(f"No config.yaml in {args.resume_from}, using {args.config}")
    else:
        config = load_config(args.config)

    # Apply CLI overrides
    if args.debug:
        config.setdefault("debug", {})["enabled"] = True
    if args.max_concurrent:
        config.setdefault("parallel", {})["max_concurrent"] = args.max_concurrent
    if args.sequential:
        config.setdefault("parallel", {})["enabled"] = False
    if args.no_resume:
        config.setdefault("output", {})["resume"] = False
    if args.langfuse:
        config.setdefault("observability", {}).setdefault("langfuse", {})["enabled"] = True

    logger.info(f"Starting evaluation with config: {args.config}")

    # Run with Rich Live progress display
    with Live(console=console, refresh_per_second=2) as live:
        results = run_evaluation(
            config,
            config_path=args.config,
            resume_from=args.resume_from,
            live=live,
            verbose=args.verbose,
        )

    logger.info("Evaluation complete!")
    console.print("[bold green]✅ Evaluation complete![/bold green]")


if __name__ == "__main__":
    main()

