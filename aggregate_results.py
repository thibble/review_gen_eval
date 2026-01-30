#!/usr/bin/env python3
"""Aggregate MAE vs generation time from all output folders with results."""

import json
import logging
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent / "outputs"

# Strategy colors
STRATEGY_COLORS = {
    "zero_shot": "#1f77b4",
    "zero_shot_role": "#ff7f0e",
    "zero_shot_iclr": "#2ca02c",
    "few_shot_iclr": "#d62728",
    "zero_shot_iclr_cot": "#9467bd",
}


def load_generation_times(run_dir: Path) -> dict[str, list[float]]:
    """Load generation times per strategy from review files."""
    reviews_dir = run_dir / "reviews"
    if not reviews_dir.exists():
        return {}
    
    times_by_strategy: dict[str, list[float]] = defaultdict(list)
    
    for strategy_dir in reviews_dir.iterdir():
        if not strategy_dir.is_dir() or strategy_dir.name == "gt":
            continue
        
        strategy = strategy_dir.name
        for review_file in strategy_dir.glob("*.json"):
            try:
                with open(review_file) as f:
                    data = json.load(f)
                    if "generation_time_sec" in data:
                        times_by_strategy[strategy].append(data["generation_time_sec"])
            except (json.JSONDecodeError, KeyError):
                continue
    
    return dict(times_by_strategy)


def aggregate_results() -> list[dict]:
    """Aggregate MAE and generation time from all valid output folders."""
    results = []
    
    for run_dir in sorted(OUTPUTS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        
        eval_file = run_dir / "results" / "evaluation_results.json"
        config_file = run_dir / "config.json"
        
        if not eval_file.exists():
            logger.info(f"Skipping {run_dir.name}: no evaluation_results.json")
            continue
        
        # Load config for model name
        model_name = "unknown"
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
                model_name = config.get("llm", {}).get("model", "unknown")
        
        # Load evaluation results (MAE)
        with open(eval_file) as f:
            eval_data = json.load(f)
        
        rating_metrics = eval_data.get("rating_alignment", {}).get("metrics", {})
        if not rating_metrics:
            logger.info(f"Skipping {run_dir.name}: no rating_alignment metrics")
            continue
        
        # Load generation times
        gen_times = load_generation_times(run_dir)
        
        for strategy, metrics in rating_metrics.items():
            mae = metrics.get("mae")
            times = gen_times.get(strategy, [])
            
            if mae is None or not times:
                continue
            
            avg_time = np.mean(times)
            results.append({
                "run": run_dir.name,
                "model": model_name,
                "strategy": strategy,
                "mae": mae,
                "avg_gen_time_sec": avg_time,
                "n_reviews": len(times),
            })
            logger.info(f"{run_dir.name}/{strategy}: MAE={mae:.3f}, time={avg_time:.2f}s")
    
    return results


def plot_mae_vs_time(results: list[dict], output_path: Path):
    """Create 2D scatter plot of MAE vs avg generation time."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Group by model for different markers
    models = sorted(set(r["model"] for r in results))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h']
    model_markers = {m: markers[i % len(markers)] for i, m in enumerate(models)}
    
    # Plot each point
    for r in results:
        color = STRATEGY_COLORS.get(r["strategy"], "#888888")
        marker = model_markers.get(r["model"], 'o')
        ax.scatter(
            r["avg_gen_time_sec"], 
            r["mae"], 
            c=color, 
            marker=marker, 
            s=100, 
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5,
        )
    
    # Create legend entries
    # Strategy legend (colors)
    strategy_handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c, 
                   markersize=10, label=s.replace('_', ' '))
        for s, c in STRATEGY_COLORS.items()
    ]
    
    # Model legend (markers)
    model_handles = [
        plt.Line2D([0], [0], marker=m, color='gray', markersize=10, 
                   linestyle='', label=model)
        for model, m in model_markers.items()
    ]
    
    # Two legends
    legend1 = ax.legend(handles=strategy_handles, loc='upper right', 
                        title='Strategy', fontsize=9)
    ax.add_artist(legend1)
    ax.legend(handles=model_handles, loc='lower right', title='Model', fontsize=9)
    
    ax.set_xlabel('Average Generation Time (seconds)', fontsize=12)
    ax.set_ylabel('MAE (Mean Absolute Error)', fontsize=12)
    ax.set_title('MAE vs Review Generation Time\n(Across Models and Strategies)', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add annotations for extreme points
    if results:
        best_mae = min(results, key=lambda x: x["mae"])
        fastest = min(results, key=lambda x: x["avg_gen_time_sec"])
        
        ax.annotate(
            f'Best MAE: {best_mae["model"]}\n{best_mae["strategy"]}',
            xy=(best_mae["avg_gen_time_sec"], best_mae["mae"]),
            xytext=(10, 10), textcoords='offset points',
            fontsize=8, alpha=0.8,
            arrowprops=dict(arrowstyle='->', alpha=0.5)
        )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved plot to {output_path}")
    plt.close()


def main():
    results = aggregate_results()
    
    if not results:
        logger.error("No valid results found!")
        return
    
    logger.info(f"\nAggregated {len(results)} data points from {len(set(r['run'] for r in results))} runs")
    
    output_path = OUTPUTS_DIR / "mae_vs_generation_time.png"
    plot_mae_vs_time(results, output_path)


if __name__ == "__main__":
    main()

