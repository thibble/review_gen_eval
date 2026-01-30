#!/usr/bin/env python3
"""Regenerate slide charts with consistent styling: single color, highlight best."""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths
RESULTS_PATH = Path("/Users/mikhailandreev/code/tum/hottopics/review_gen_eval/outputs/_final_gpt_5_1_nano_full_20260115_144516/results")
OUTPUT_DIR = RESULTS_PATH / "slide_charts"
OUTPUT_DIR.mkdir(exist_ok=True)

# Style settings
BASE_COLOR = "#2E86AB"  # Nice blue
HIGHLIGHT_COLOR = "#48B8D0"  # Slightly brighter blue for best
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Strategy display names (short for readability)
STRATEGY_NAMES = {
    "zero_shot": "ZS",
    "zero_shot_role": "ZS+R",
    "zero_shot_role_cot": "ZS+R+C",
    "zero_shot_iclr": "ZS+I",
    "zero_shot_iclr_cot": "ZS+I+C",
    "few_shot": "FS",
    "few_shot_cot": "FS+C",
    "few_shot_role": "FS+R",
    "few_shot_role_cot": "FS+R+C",
    "few_shot_iclr": "FS+I",
    "few_shot_iclr_cot": "FS+I+C",
    "few_shot_full_text": "FS+Full",
}

# Order for display (matching paper Table 2)
STRATEGY_ORDER = [
    "zero_shot", "zero_shot_role", "zero_shot_role_cot", "zero_shot_iclr", "zero_shot_iclr_cot",
    "few_shot", "few_shot_cot", "few_shot_role", "few_shot_role_cot", 
    "few_shot_iclr", "few_shot_iclr_cot", "few_shot_full_text"
]


def load_results() -> dict:
    """Load evaluation results JSON."""
    with open(RESULTS_PATH / "evaluation_results.json") as f:
        return json.load(f)


def create_bar_chart(
    data: dict[str, float],
    title: str,
    ylabel: str,
    filename: str,
    higher_is_better: bool = True,
    show_pct: bool = False,
    y_min: float = None,
):
    """Create a bar chart with single color and highlighted best."""
    # Filter and order strategies
    strategies = [s for s in STRATEGY_ORDER if s in data]
    values = [data[s] for s in strategies]
    labels = [STRATEGY_NAMES.get(s, s) for s in strategies]
    
    # Find best (handle ties)
    if higher_is_better:
        best_val = max(values)
    else:
        best_val = min(values)
    
    # Colors: base color for all, highlight for ALL tied best values
    # Use relative tolerance (0.1% of value range) to handle different scales
    value_range = max(values) - min(values)
    tolerance = max(0.001, value_range * 0.001)  # very small tolerance
    colors = []
    best_indices = []
    for i, v in enumerate(values):
        if abs(v - best_val) < tolerance:
            colors.append(HIGHLIGHT_COLOR)
            best_indices.append(i)
        else:
            colors.append(BASE_COLOR)
    
    # Create figure with FIXED size
    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(range(len(values)), values, color=colors, edgecolor='white', linewidth=0.5, width=0.7)
    
    # Add value labels on bars
    y_range = max(values) - (y_min if y_min else min(values))
    offset = y_range * 0.02
    for i, (bar, val) in enumerate(zip(bars, values)):
        fmt = f"{val:.1f}%" if show_pct else f"{val:.2f}"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset, 
                fmt, ha='center', va='bottom', fontsize=9, fontweight='bold' if i in best_indices else 'normal')
    
    # Styling
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold', pad=10)
    
    if y_min is not None:
        ax.set_ylim(bottom=y_min)
    
    # Add horizontal line at best value
    ax.axhline(y=best_val, color=HIGHLIGHT_COLOR, linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Fixed margins for consistent sizing (no bbox_inches='tight')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.12)
    plt.savefig(OUTPUT_DIR / filename, dpi=150, facecolor='white')
    plt.close()
    print(f"Saved: {filename}")


def main():
    results = load_results()
    
    # 1. Rating Accuracy (from MAE: accuracy = (1 - MAE/9) * 100)
    rating_data = results["rating_alignment"]["metrics"]
    rating_accuracy = {
        k: (1 - v["mae"] / 9) * 100 
        for k, v in rating_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        rating_accuracy,
        "Rating Accuracy by Prompting Strategy",
        "Rating Accuracy (%)",
        "rating_accuracy_bar.png",
        higher_is_better=True,
        show_pct=True,
        y_min=75,
    )
    
    # 2. Exact Match Rate
    exact_match = {
        k: v["exact_match_pct"] 
        for k, v in rating_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        exact_match,
        "Exact Match Rate by Prompting Strategy",
        "Exact Match (%)",
        "metric_exact_match.png",
        higher_is_better=True,
        show_pct=True,
        y_min=20,
    )
    
    # 3. Decision Accuracy
    decision_acc = {
        k: v["decision_accuracy_pct"] 
        for k, v in rating_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        decision_acc,
        "Decision Accuracy by Prompting Strategy",
        "Decision Accuracy (%)",
        "metric_decision_accuracy.png",
        higher_is_better=True,
        show_pct=True,
        y_min=40,
    )
    
    # 4. Elo Ratings (vs Styled Human Reviews - from paper Table 2)
    # These values are from comparisons against style-transferred human reviews
    elo_styled = {
        "zero_shot": 1575,
        "zero_shot_role": 1561,
        "zero_shot_role_cot": 1563,
        "zero_shot_iclr": 1559,
        "zero_shot_iclr_cot": 1545,
        "few_shot": 1533,
        "few_shot_cot": 1600,  # Best
        "few_shot_role": 1564,
        "few_shot_role_cot": 1544,
        "few_shot_iclr": 1533,
        "few_shot_iclr_cot": 1399,
        "few_shot_full_text": 1553,
    }
    create_bar_chart(
        elo_styled,
        "Elo Rating by Prompting Strategy (vs Styled Human)",
        "Elo Rating",
        "metric_elo.png",
        higher_is_better=True,
        y_min=1350,
    )
    
    # 5. Absolute Quality
    quality_data = results["absolute_quality"]["metrics"]["per_strategy"]
    quality_filtered = {
        k: v["mean"] 
        for k, v in quality_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        quality_filtered,
        "Absolute Quality Score by Prompting Strategy",
        "Quality Score (0-10)",
        "metric_quality.png",
        higher_is_better=True,
        y_min=6,
    )
    
    # 6. Embedding Similarity (vs styled human reviews)
    emb_data = results["embedding_similarity_human_styled"]["metrics"]["per_strategy"]
    emb_filtered = {
        k: v["mean"] 
        for k, v in emb_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        emb_filtered,
        "Embedding Similarity to Styled Human Reviews",
        "Cosine Similarity",
        "metric_embedding_sim.png",
        higher_is_better=True,
        y_min=0.75,
    )
    
    # 7. MAE Comparison (lower is better)
    mae_data = {
        k: v["mae"] 
        for k, v in rating_data.items() 
        if k in STRATEGY_ORDER
    }
    create_bar_chart(
        mae_data,
        "Mean Absolute Error by Prompting Strategy",
        "MAE (lower is better)",
        "mae_comparison.png",
        higher_is_better=False,
        y_min=1.2,
    )
    
    print("\nAll charts regenerated!")
    
    # Print summary of best performers
    print("\n=== Best Performers ===")
    print(f"Rating Accuracy: {max(rating_accuracy, key=rating_accuracy.get)} ({max(rating_accuracy.values()):.1f}%)")
    print(f"Exact Match: {max(exact_match, key=exact_match.get)} ({max(exact_match.values()):.1f}%)")
    print(f"Decision Accuracy: {max(decision_acc, key=decision_acc.get)} ({max(decision_acc.values()):.1f}%)")
    print(f"Elo Rating (styled): {max(elo_styled, key=elo_styled.get)} ({max(elo_styled.values()):.0f})")
    print(f"Quality Score: {max(quality_filtered, key=quality_filtered.get)} ({max(quality_filtered.values()):.2f})")
    print(f"Embedding Sim: {max(emb_filtered, key=emb_filtered.get)} ({max(emb_filtered.values()):.3f})")
    print(f"MAE (lowest): {min(mae_data, key=mae_data.get)} ({min(mae_data.values()):.2f})")


if __name__ == "__main__":
    main()
