#!/usr/bin/env python3
"""Combine rating distributions from new and old evaluation results.

Creates a combined rating distribution figure that includes:
- New results from the current evaluation
- Old "positive-only" few-shot results for ablation comparison
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
NEW_RESULTS = Path("outputs/_final_gpt_5_1_nano_full_20260115_144516/results/evaluation_results.json")
OLD_RESULTS = Path("outputs/_final_gpt_5_1_nano_full_20260114_140408/results/evaluation_results.json")
OUTPUT_DIR = Path("outputs/_final_gpt_5_1_nano_full_20260115_144516/results/figures")

# Display names for strategies (consistent with paper)
DISPLAY_NAMES = {
    # Zero-shot
    "zero_shot": "ZS",
    "zero_shot_role": "ZS+Role",
    "zero_shot_role_cot": "ZS+Role+CoT",
    "zero_shot_iclr": "ZS+ICLR",
    "zero_shot_iclr_cot": "ZS+ICLR+CoT",
    # Few-shot
    "few_shot": "FS",
    "few_shot_cot": "FS+CoT",
    "few_shot_role": "FS+Role",
    "few_shot_role_cot": "FS+Role+CoT",
    "few_shot_iclr": "FS+ICLR",
    "few_shot_iclr_cot": "FS+ICLR+CoT",
    "few_shot_full_text": "FS Full-Text",
    # Ablation (positive-only examples)
    "few_shot_pos_only": "FS Full-Text (pos)",
    "few_shot_abstract_pos_only": "FS (pos)",
    # Human baselines
    "human": "Human",
    "human_styled": "Human (styled)",
}


def load_per_paper_ratings(results: dict, strategy: str) -> tuple[list, list]:
    """Extract generated and human ratings for a strategy."""
    per_paper = results.get("rating_alignment", {}).get("per_paper_results", [])
    gen_ratings = []
    human_ratings = []
    
    for p in per_paper:
        if p.get("strategy") == strategy:
            gen_ratings.append(p.get("gen_rating"))
            human_ratings.extend(p.get("human_ratings", []))
    
    return gen_ratings, human_ratings


def main():
    # Load results
    with open(NEW_RESULTS) as f:
        new_results = json.load(f)
    with open(OLD_RESULTS) as f:
        old_results = json.load(f)
    
    # Define strategy order (new strategies + ablation)
    new_strategies = [
        "zero_shot", "zero_shot_role", "zero_shot_role_cot", 
        "zero_shot_iclr", "zero_shot_iclr_cot",
        "few_shot", "few_shot_cot", "few_shot_role", "few_shot_role_cot",
        "few_shot_iclr", "few_shot_iclr_cot", "few_shot_full_text",
    ]
    ablation_strategies = ["few_shot_pos_only", "few_shot_abstract_pos_only"]
    all_strategies = new_strategies + ablation_strategies + ["human"]
    
    # Collect ratings
    ratings_data = {}
    
    # New results
    for s in new_strategies:
        gen, human = load_per_paper_ratings(new_results, s)
        if gen:
            ratings_data[s] = {"gen": gen, "human": human}
            logger.info(f"{s}: {len(gen)} papers")
    
    # Old positive-only results (renamed)
    gen_old_full, human_old = load_per_paper_ratings(old_results, "few_shot")
    if gen_old_full:
        ratings_data["few_shot_pos_only"] = {"gen": gen_old_full, "human": human_old}
        logger.info(f"few_shot_pos_only: {len(gen_old_full)} papers")
    
    gen_old_abs, _ = load_per_paper_ratings(old_results, "few_shot_abstract_only")
    if gen_old_abs:
        ratings_data["few_shot_abstract_pos_only"] = {"gen": gen_old_abs, "human": human_old}
        logger.info(f"few_shot_abstract_pos_only: {len(gen_old_abs)} papers")
    
    # Human ratings (from new results)
    gen_human, human_human = load_per_paper_ratings(new_results, "human_styled")
    if human_human:
        # For human, generated = human (they're the same)
        ratings_data["human"] = {"gen": human_human[:38], "human": human_human}  # First 38 as "generated"
    
    # Create figure
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
    })
    
    strategies_to_plot = [s for s in all_strategies if s in ratings_data]
    n_strategies = len(strategies_to_plot)
    
    fig, ax = plt.subplots(figsize=(14, 5))
    
    positions = np.arange(n_strategies)
    width = 0.35
    
    # Collect data for violin plots
    gen_data = [ratings_data[s]["gen"] for s in strategies_to_plot]
    
    # Create violin plot for generated ratings
    parts = ax.violinplot(gen_data, positions=positions, widths=0.7, showmeans=True, showmedians=False)
    
    # Color the violins
    for i, pc in enumerate(parts['bodies']):
        if strategies_to_plot[i] in ablation_strategies:
            pc.set_facecolor('#ff9999')  # Light red for ablation
            pc.set_edgecolor('#cc0000')
        elif strategies_to_plot[i] == "human":
            pc.set_facecolor('#8c564b')
            pc.set_edgecolor('#5c3625')
        else:
            pc.set_facecolor('#1f77b4')
            pc.set_edgecolor('#0d3d6b')
        pc.set_alpha(0.7)
    
    # Style the mean line
    parts['cmeans'].set_color('black')
    parts['cmeans'].set_linewidth(1.5)
    
    # Add horizontal line for human mean
    human_mean = np.mean(ratings_data.get("human", {}).get("gen", [5.4]))
    ax.axhline(y=human_mean, color='#8c564b', linestyle='--', linewidth=1, alpha=0.7, label=f'Human mean ({human_mean:.1f})')
    
    # Labels
    ax.set_xticks(positions)
    ax.set_xticklabels([DISPLAY_NAMES.get(s, s) for s in strategies_to_plot], rotation=45, ha="right")
    ax.set_ylabel("Rating (1-10)")
    ax.set_title("Rating Distributions Across Strategies")
    ax.set_ylim(1, 10)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "rating_distribution_combined.pdf"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_path}")
    
    # Also save as the main rating_distribution.pdf
    plt.savefig(OUTPUT_DIR / "rating_distribution.pdf", dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {OUTPUT_DIR / 'rating_distribution.pdf'}")
    
    plt.close()


if __name__ == "__main__":
    main()
