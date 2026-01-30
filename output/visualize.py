"""Visualization module for evaluation results."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Classic color palette for strategies (matplotlib tab10)
STRATEGY_COLORS = {
    "zero_shot": "#1f77b4",  # blue
    "zero_shot_role": "#ff7f0e",  # orange
    "zero_shot_iclr": "#2ca02c",  # green
    "few_shot_iclr": "#d62728",  # red
    "zero_shot_iclr_cot": "#9467bd",  # purple
    "human": "#8c564b",  # brown
}

# Short display names for strategies (for chart labels)
STRATEGY_DISPLAY_NAMES = {
    # Zero-shot strategies
    "zero_shot": "ZS",
    "zero_shot_simple": "ZS",  # legacy name
    "zero_shot_role": "ZS+Role",
    "zero_shot_role_cot": "ZS+Role+CoT",
    "zero_shot_iclr": "ZS+ICLR",
    "zero_shot_iclr_cot": "ZS+ICLR+CoT",
    # Few-shot strategies
    "few_shot": "FS",
    "few_shot_cot": "FS+CoT",
    "few_shot_full_text": "FS Full-Text",
    "few_shot_abstract_only": "FS",  # legacy name
    "few_shot_role": "FS+Role",
    "few_shot_role_cot": "FS+Role+CoT",
    "few_shot_iclr": "FS+ICLR",
    "few_shot_iclr_cot": "FS+ICLR+CoT",
    # Human baselines
    "human": "Human",
    "human_styled": "Human (styled)",
}


def get_display_name(strategy: str) -> str:
    """Get short display name for a strategy."""
    return STRATEGY_DISPLAY_NAMES.get(strategy, strategy.replace("_", " ").title())


def setup_style():
    """Apply publication-quality matplotlib style."""
    plt.style.use("default")
    # Use serif fonts (fallback to DejaVu Serif if LaTeX unavailable)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "text.usetex": False,  # Disable LaTeX to avoid dependency issues
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def plot_strategy_comparison(all_results: dict, output_dir: Path) -> Path:
    """Create bar chart comparing metrics across strategies.

    Args:
        all_results: Full evaluation results dict containing all evaluator outputs
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    setup_style()

    # Extract metrics from all_results
    rating_metrics = all_results.get("rating_alignment", {}).get("metrics", {})
    if not rating_metrics:
        logger.warning("No rating_alignment metrics found for strategy comparison")
        return None

    elo_ratings = all_results.get("llm_judge", {}).get("metrics", {}).get("elo_ratings")
    judge_model = all_results.get("llm_judge", {}).get("config", {}).get("judge_model")
    embedding_human = all_results.get("embedding_similarity_human", {}).get("metrics", {}).get("per_strategy")
    embedding_styled = all_results.get("embedding_similarity_human_styled", {}).get("metrics", {}).get("per_strategy")

    strategies = list(rating_metrics.keys())
    n_strategies = len(strategies)

    # Count optional panels
    n_optional = sum([
        elo_ratings is not None,
        embedding_human is not None,
        embedding_styled is not None,
    ])
    n_plots = 3 + n_optional

    fig, axes = plt.subplots(1, n_plots, figsize=(4.5 * n_plots, 5))
    fig.suptitle("Strategy Comparison", fontsize=16, fontweight="bold")

    # Plot base metrics (3 panels)
    metric_names = ["exact_match_pct", "mae", "decision_accuracy_pct"]
    metric_labels = ["Exact Match %", "Rating Accuracy %", "Decision Accuracy %"]

    for ax, metric_name, metric_label in zip(axes[:3], metric_names, metric_labels):
        values = [rating_metrics[s].get(metric_name, 0) for s in strategies]
        if metric_name == "mae":
            values = [(1 - v / 9) * 100 for v in values]
        colors = [STRATEGY_COLORS.get(s, "#888888") for s in strategies]

        bars = ax.bar(range(n_strategies), values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(n_strategies))
        ax.set_xticklabels([get_display_name(s) for s in strategies], fontsize=9, rotation=45, ha="right")
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label, fontsize=12)

        for bar, val in zip(bars, values):
            ax.annotate(
                f"{val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=10,
            )
        ax.set_ylim(0, max(values) * 1.15 if values else 1)
        ax.grid(axis="y", alpha=0.3)

    # Track which axis index we're at for optional panels
    ax_idx = 3

    # Elo ratings panel
    if elo_ratings:
        ax = axes[ax_idx]
        ax_idx += 1
        elo_strategies = [s for s in strategies if s in elo_ratings]
        for s in elo_ratings:
            if s not in elo_strategies:
                elo_strategies.append(s)

        values = [elo_ratings.get(s, 0) for s in elo_strategies]
        colors = [STRATEGY_COLORS.get(s, "#888888") for s in elo_strategies]

        bars = ax.bar(range(len(elo_strategies)), values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(elo_strategies)))
        ax.set_xticklabels([get_display_name(s) for s in elo_strategies], fontsize=9, rotation=45, ha="right")
        ax.set_ylabel("Elo Rating")
        ax.set_title(f"Elo ({judge_model})" if judge_model else "Elo (LLM Judge)", fontsize=12)

        for bar, val in zip(bars, values):
            ax.annotate(f"{val:.0f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(min(values) * 0.9, max(values) * 1.05)
        ax.grid(axis="y", alpha=0.3)

    # Embedding similarity vs human panel
    if embedding_human:
        ax = axes[ax_idx]
        ax_idx += 1
        emb_strategies = [s for s in strategies if s in embedding_human]
        values = [embedding_human[s]["mean"] for s in emb_strategies]
        colors = [STRATEGY_COLORS.get(s, "#888888") for s in emb_strategies]

        bars = ax.bar(range(len(emb_strategies)), values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(emb_strategies)))
        ax.set_xticklabels([get_display_name(s) for s in emb_strategies], fontsize=9, rotation=45, ha="right")
        ax.set_ylabel("Cosine Similarity")
        ax.set_title("Emb. Sim. (vs human)", fontsize=12)

        for bar, val in zip(bars, values):
            ax.annotate(f"{val:.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)

    # Embedding similarity vs human_styled panel
    if embedding_styled:
        ax = axes[ax_idx]
        ax_idx += 1
        emb_strategies = [s for s in strategies if s in embedding_styled]
        values = [embedding_styled[s]["mean"] for s in emb_strategies]
        colors = [STRATEGY_COLORS.get(s, "#888888") for s in emb_strategies]

        bars = ax.bar(range(len(emb_strategies)), values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(emb_strategies)))
        ax.set_xticklabels([get_display_name(s) for s in emb_strategies], fontsize=9, rotation=45, ha="right")
        ax.set_ylabel("Cosine Similarity")
        ax.set_title("Emb. Sim. (vs styled)", fontsize=12)

        for bar, val in zip(bars, values):
            ax.annotate(f"{val:.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "strategy_comparison.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved strategy comparison to {output_path}")
    return output_path


def plot_rating_scatter(results: dict, output_dir: Path) -> Path:
    """Create scatter plot of generated vs human ratings.

    Args:
        results: Evaluation results dict with 'per_paper_results' key
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    setup_style()

    per_paper = results.get("per_paper_results", [])
    if not per_paper:
        logger.warning("No per-paper results for scatter plot")
        return None

    # Group by strategy
    strategies = sorted(set(r["strategy"] for r in per_paper))
    n_strategies = len(strategies)

    fig, axes = plt.subplots(1, n_strategies, figsize=(5 * n_strategies, 5), squeeze=False)
    axes = axes[0]

    fig.suptitle("Generated vs Human Ratings", fontsize=16, fontweight="bold")

    for ax, strategy in zip(axes, strategies):
        strategy_results = [r for r in per_paper if r["strategy"] == strategy]

        gen_ratings = [r["gen_rating"] for r in strategy_results]
        human_avgs = [r["human_avg"] for r in strategy_results]

        color = STRATEGY_COLORS.get(strategy, "#888888")

        # Scatter plot
        ax.scatter(
            human_avgs,
            gen_ratings,
            c=color,
            s=100,
            alpha=0.7,
            edgecolors="black",
            linewidth=0.5,
        )

        # Perfect prediction line
        ax.plot([1, 10], [1, 10], "--", color="gray", alpha=0.7, label="Perfect")

        # Add correlation
        if len(gen_ratings) > 1:
            corr = np.corrcoef(human_avgs, gen_ratings)[0, 1]
            ax.text(
                0.05,
                0.95,
                f"r = {corr:.2f}",
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment="top",
                fontweight="bold",
            )

        ax.set_xlabel("Human Average Rating")
        ax.set_ylabel("Generated Rating")
        ax.set_title(get_display_name(strategy), fontsize=12)
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(0.5, 10.5)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")

    plt.tight_layout()

    output_path = output_dir / "rating_scatter.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved rating scatter to {output_path}")
    return output_path


def plot_rating_distribution(results: dict, output_dir: Path) -> Path:
    """Create violin/box plot comparing rating distributions.

    Args:
        results: Evaluation results dict with 'per_paper_results' key
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    setup_style()

    per_paper = results.get("per_paper_results", [])
    if not per_paper:
        logger.warning("No per-paper results for distribution plot")
        return None

    # Collect all ratings (exclude human_styled)
    data = []
    for r in per_paper:
        if r["strategy"] == "human_styled":
            continue
        data.append({"Rating": r["gen_rating"], "Source": r["strategy"], "Type": "Generated"})
        for hr in r["human_ratings"]:
            data.append({"Rating": hr, "Source": r["strategy"], "Type": "Human"})

    # Convert to format for seaborn
    import pandas as pd

    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Rating Distribution: Generated vs Human", fontsize=16, fontweight="bold")

    # Create violin plot with classic colors
    palette = {"Generated": "#1f77b4", "Human": "#ff7f0e"}
    sns.violinplot(
        data=df,
        x="Source",
        y="Rating",
        hue="Type",
        split=True,
        inner="box",
        palette=palette,
        ax=ax,
    )

    ax.set_xlabel("Strategy")
    ax.set_ylabel("Rating (1-10)")
    # Fix tick labels for strategies
    unique_sources = df["Source"].unique()
    ax.set_xticks(range(len(unique_sources)))
    ax.set_xticklabels([get_display_name(s) for s in unique_sources], rotation=45, ha="right")
    ax.legend(title="", loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = output_dir / "rating_distribution.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved rating distribution to {output_path}")
    return output_path


def plot_paper_heatmap(results: dict, output_dir: Path) -> Path:
    """Create heatmap showing deviation from human average per paper/strategy.

    Args:
        results: Evaluation results dict with 'per_paper_results' key
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    setup_style()

    per_paper = results.get("per_paper_results", [])
    if not per_paper:
        logger.warning("No per-paper results for heatmap")
        return None

    # Build matrix: papers x strategies
    strategies = sorted(set(r["strategy"] for r in per_paper))
    paper_ids = sorted(set(r["paper_id"] for r in per_paper))

    # Create deviation matrix (generated - human_avg)
    matrix = np.full((len(paper_ids), len(strategies)), np.nan)
    for r in per_paper:
        i = paper_ids.index(r["paper_id"])
        j = strategies.index(r["strategy"])
        matrix[i, j] = r["gen_rating"] - r["human_avg"]

    fig, ax = plt.subplots(figsize=(max(8, len(strategies) * 2), max(6, len(paper_ids) * 0.4)))
    fig.suptitle("Rating Deviation from Human Average", fontsize=16, fontweight="bold")

    # Create heatmap with RdBu colormap (classic diverging)
    im = ax.imshow(matrix, cmap="RdBu_r", aspect="auto", vmin=-3, vmax=3)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Deviation (Gen - Human)")

    # Labels
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([get_display_name(s) for s in strategies], fontsize=10, rotation=45, ha="right")
    ax.set_yticks(range(len(paper_ids)))
    ax.set_yticklabels([f"Paper {pid}" for pid in paper_ids], fontsize=9)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Paper")

    # Add value annotations
    for i in range(len(paper_ids)):
        for j in range(len(strategies)):
            if not np.isnan(matrix[i, j]):
                val = matrix[i, j]
                color = "white" if abs(val) > 1.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{val:+.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )

    plt.tight_layout()

    output_path = output_dir / "paper_heatmap.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved paper heatmap to {output_path}")
    return output_path


def plot_absolute_quality(results: dict, output_dir: Path) -> Path:
    """Create bar chart showing absolute quality scores per strategy.

    Args:
        results: Absolute quality evaluation results
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    setup_style()

    per_strategy = results.get("metrics", {}).get("per_strategy", {})
    if not per_strategy:
        logger.warning("No per_strategy metrics for absolute quality plot")
        return None

    strategies = list(per_strategy.keys())
    means = [per_strategy[s]["mean"] for s in strategies]
    stds = [per_strategy[s]["std"] for s in strategies]
    colors = [STRATEGY_COLORS.get(s, "#888888") for s in strategies]

    fig, ax = plt.subplots(figsize=(max(8, len(strategies) * 1.5), 5))
    fig.suptitle("Absolute Review Quality (0-10)", fontsize=16, fontweight="bold")

    bars = ax.bar(
        range(len(strategies)), means, yerr=stds, color=colors,
        edgecolor="black", linewidth=0.5, capsize=4
    )
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([get_display_name(s) for s in strategies], fontsize=9, rotation=45, ha="right")
    ax.set_ylabel("Quality Score")
    ax.set_ylim(0, 10)
    ax.grid(axis="y", alpha=0.3)

    # Add value annotations
    for bar, mean, std in zip(bars, means, stds):
        ax.annotate(
            f"{mean:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    plt.tight_layout()
    output_path = output_dir / "absolute_quality.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved absolute quality chart to {output_path}")
    return output_path


def plot_embedding_similarity_boxplot(
    results_human: dict | None,
    results_styled: dict | None,
    output_dir: Path,
) -> Path:
    """Create boxplot showing embedding similarity distributions per strategy.

    Args:
        results_human: Embedding similarity results vs human
        results_styled: Embedding similarity results vs human_styled
        output_dir: Directory to save figure

    Returns:
        Path to saved figure
    """
    import pandas as pd

    setup_style()

    # Collect data for boxplot
    data = []

    if results_human:
        for r in results_human.get("per_paper_results", []):
            data.append({
                "Strategy": r["strategy"],
                "Similarity": r["similarity"],
                "Reference": "vs Human",
            })

    if results_styled:
        for r in results_styled.get("per_paper_results", []):
            data.append({
                "Strategy": r["strategy"],
                "Similarity": r["similarity"],
                "Reference": "vs Styled",
            })

    if not data:
        logger.warning("No embedding similarity data for boxplot")
        return None

    df = pd.DataFrame(data)

    # Determine number of subplots based on available data
    refs = df["Reference"].unique()
    n_plots = len(refs)

    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5), squeeze=False)
    axes = axes[0]
    fig.suptitle("Embedding Similarity Distribution", fontsize=16, fontweight="bold")

    for ax, ref in zip(axes, refs):
        ref_df = df[df["Reference"] == ref]
        strategies = sorted(ref_df["Strategy"].unique())

        # Create boxplot data
        box_data = [ref_df[ref_df["Strategy"] == s]["Similarity"].values for s in strategies]
        colors = [STRATEGY_COLORS.get(s, "#888888") for s in strategies]

        bp = ax.boxplot(box_data, patch_artist=True, tick_labels=[get_display_name(s) for s in strategies])
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel("Cosine Similarity")
        ax.set_title(ref, fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "embedding_similarity_boxplot.pdf"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved embedding similarity boxplot to {output_path}")
    return output_path


def generate_all_visualizations(results_path: Path, output_dir: Path = None) -> list[Path]:
    """Generate all visualizations from evaluation results.

    Args:
        results_path: Path to evaluation_results.json
        output_dir: Directory to save figures (default: results_path.parent/figures)

    Returns:
        List of paths to generated figures
    """
    # Load results
    with open(results_path) as f:
        all_results = json.load(f)

    if output_dir is None:
        output_dir = results_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    generated = []

    # Get rating_alignment results for plots that need it directly
    rating_results = all_results.get("rating_alignment", {})

    if rating_results:
        # 1. Strategy comparison bar chart (extracts all metrics internally)
        path = plot_strategy_comparison(all_results, output_dir)
        if path:
            generated.append(path)

        # 2. Generated vs Human scatter plot
        path = plot_rating_scatter(rating_results, output_dir)
        if path:
            generated.append(path)

        # 3. Rating distribution violin plot
        path = plot_rating_distribution(rating_results, output_dir)
        if path:
            generated.append(path)

        # 4. Per-paper heatmap
        path = plot_paper_heatmap(rating_results, output_dir)
        if path:
            generated.append(path)

    # 5. Absolute quality scores
    absolute_quality_results = all_results.get("absolute_quality", {})
    if absolute_quality_results:
        path = plot_absolute_quality(absolute_quality_results, output_dir)
        if path:
            generated.append(path)

    # 6. Embedding similarity boxplot
    emb_human = all_results.get("embedding_similarity_human", {})
    emb_styled = all_results.get("embedding_similarity_human_styled", {})
    if emb_human or emb_styled:
        path = plot_embedding_similarity_boxplot(emb_human, emb_styled, output_dir)
        if path:
            generated.append(path)

    logger.info(f"Generated {len(generated)} visualizations in {output_dir}")
    return generated


if __name__ == "__main__":
    # CLI for generating visualizations
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Generate evaluation visualizations")
    parser.add_argument(
        "results_path",
        type=Path,
        help="Path to evaluation_results.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output directory for figures",
    )

    args = parser.parse_args()
    generate_all_visualizations(args.results_path, args.output)

