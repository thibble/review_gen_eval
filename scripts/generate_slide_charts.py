#!/usr/bin/env python3
"""Generate beautiful charts for slide deck from evaluation results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Light, clean styling
plt.style.use('seaborn-v0_8-whitegrid')

# Color palette - professional blues and teals
COLORS = {
    'primary': '#0284C7',      # Sky blue
    'secondary': '#0D9488',    # Teal
    'accent': '#7C3AED',       # Violet
    'gradient': ['#0EA5E9', '#0284C7', '#0369A1', '#1D4ED8', '#4F46E5', '#7C3AED', '#9333EA', '#C026D3'],
    'text': '#1E293B',
    'grid': '#CBD5E1',
    'bg': '#FFFFFF',
}

# Strategy display names and order
STRATEGY_ORDER = [
    'zero_shot',
    'zero_shot_role', 
    'zero_shot_iclr',
    'zero_shot_role_cot',
    'zero_shot_iclr_cot',
    'few_shot',
    'few_shot_role',
    'few_shot_iclr',
    'few_shot_cot',
    'few_shot_role_cot',
    'few_shot_iclr_cot',
    'few_shot_full_text',
]

STRATEGY_LABELS = {
    'zero_shot': 'Zero-Shot',
    'zero_shot_role': 'ZS + Role',
    'zero_shot_iclr': 'ZS + Guidelines',
    'zero_shot_role_cot': 'ZS + Role + CoT',
    'zero_shot_iclr_cot': 'ZS + Guide + CoT',
    'few_shot': 'Few-Shot',
    'few_shot_role': 'FS + Role',
    'few_shot_iclr': 'FS + Guidelines',
    'few_shot_cot': 'FS + CoT',
    'few_shot_role_cot': 'FS + Role + CoT',
    'few_shot_iclr_cot': 'FS + Guide + CoT',
    'few_shot_full_text': 'FS + Full Text',
    'human': 'Human',
    'human_styled': 'Human (Styled)',
}


def load_results(results_dir: Path) -> dict:
    """Load all evaluation results."""
    eval_file = results_dir / "results" / "evaluation_results.json"
    embed_file = results_dir / "embedding_similarity_human" / "results.json"
    
    with open(eval_file) as f:
        eval_data = json.load(f)
    
    with open(embed_file) as f:
        embed_data = json.load(f)
    
    return {
        'rating': eval_data.get('rating_alignment', {}).get('metrics', {}),
        'elo': eval_data.get('llm_judge', {}).get('metrics', {}).get('elo_ratings', {}),
        'quality': eval_data.get('absolute_quality', {}).get('metrics', {}).get('per_strategy', {}),
        'embedding': embed_data.get('metrics', {}).get('per_strategy', {}),
    }


def create_rating_accuracy_chart(results: dict, output_path: Path):
    """Create bar chart for rating accuracy (inverse MAE)."""
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=COLORS['bg'])
    ax.set_facecolor(COLORS['bg'])
    
    strategies = [s for s in STRATEGY_ORDER if s in results['rating']]
    mae_values = [results['rating'][s]['mae'] for s in strategies]
    
    # Convert MAE to accuracy (higher is better) - using inverse
    # Max MAE for scale = 3 (range 1-10 ratings)
    accuracy = [(3 - mae) / 3 * 100 for mae in mae_values]  # percentage accuracy
    
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    
    # Gradient colors - blues to purples
    n = len(strategies)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, n))
    
    bars = ax.bar(range(n), accuracy, color=colors, edgecolor='#64748B', linewidth=0.5, width=0.75)
    
    # Add value labels on bars
    for bar, mae in zip(bars, mae_values):
        height = bar.get_height()
        ax.annotate(f'{mae:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=9, color=COLORS['text'], fontweight='bold')
    
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10, color=COLORS['text'])
    ax.set_ylabel('Rating Accuracy (%)', fontsize=12, color=COLORS['text'], fontweight='bold')
    ax.set_title('Rating Prediction Accuracy by Strategy\n(Lower MAE = Better)', 
                 fontsize=16, color=COLORS['text'], fontweight='bold', pad=20)
    
    # Styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['grid'])
    ax.spines['bottom'].set_color(COLORS['grid'])
    ax.tick_params(colors=COLORS['text'])
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, color=COLORS['grid'])
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"Saved: {output_path}")


def create_multi_metric_chart(results: dict, output_path: Path):
    """Create horizontal grouped bar chart - metrics on Y, strategies on X."""
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=COLORS['bg'])
    ax.set_facecolor(COLORS['bg'])
    
    strategies = [s for s in STRATEGY_ORDER if s in results['rating']]
    n_strategies = len(strategies)
    
    # Metric names and their data - using Rating Accuracy formula from paper
    metric_names = ['Rating Acc (%)', 'Exact Match (%)', 'Decision Acc (%)', 
                    'Quality (×10)', 'Embed Sim (%)']
    
    # Build data: each metric is a row, each strategy is a bar in that row
    metric_data = [
        [(1 - results['rating'][s]['mae'] / 9) * 100 for s in strategies],  # Rating Accuracy
        [results['rating'][s]['exact_match_pct'] for s in strategies],
        [results['rating'][s]['decision_accuracy_pct'] for s in strategies],
        [results['quality'].get(s, {}).get('mean', 0) * 10 for s in strategies],
        [results['embedding'].get(s, {}).get('mean', 0) * 100 for s in strategies],
    ]
    
    n_metrics = len(metric_names)
    y = np.arange(n_metrics)
    height = 0.065
    
    # Color scheme for each strategy - viridis gradient
    strategy_colors = plt.cm.viridis(np.linspace(0.15, 0.9, n_strategies))
    strategy_labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    
    for i, (strategy, color, label) in enumerate(zip(strategies, strategy_colors, strategy_labels)):
        values = [metric_data[m][i] for m in range(n_metrics)]
        offset = height * (i - n_strategies / 2 + 0.5)
        bars = ax.barh(y + offset, values, height, label=label, color=color, 
                       edgecolor='#64748B', linewidth=0.3, alpha=0.9)
    
    ax.set_yticks(y)
    ax.set_yticklabels(metric_names, fontsize=12, color=COLORS['text'], fontweight='bold')
    ax.set_xlabel('Score (normalized to 0-100)', fontsize=12, color=COLORS['text'], fontweight='bold')
    ax.set_title('Multi-Metric Comparison Across Prompting Strategies', 
                 fontsize=16, color=COLORS['text'], fontweight='bold', pad=20)
    
    # Legend - place outside to the right
    legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), 
                       framealpha=0.9, fontsize=9)
    legend.get_frame().set_facecolor(COLORS['bg'])
    legend.get_frame().set_edgecolor(COLORS['grid'])
    for text in legend.get_texts():
        text.set_color(COLORS['text'])
    
    # Styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['grid'])
    ax.spines['bottom'].set_color(COLORS['grid'])
    ax.tick_params(colors=COLORS['text'])
    ax.xaxis.grid(True, linestyle='--', alpha=0.3, color=COLORS['grid'])
    ax.set_axisbelow(True)
    ax.set_xlim(0, 100)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"Saved: {output_path}")


def create_metric_bar_chart(
    values: list[float],
    labels: list[str],
    ylabel: str,
    title: str,
    output_path: Path,
    value_format: str = '{:.1f}',
    ylim: tuple = None,
    higher_is_better: bool = True,
):
    """Create a bar chart for a single metric with highlighted best bar."""
    fig, ax = plt.subplots(figsize=(14, 5), facecolor=COLORS['bg'])
    ax.set_facecolor(COLORS['bg'])
    
    n = len(values)
    
    # Find best value index
    best_idx = values.index(max(values) if higher_is_better else min(values))
    
    # Colors: base color for all, highlight for best
    base_color = '#0284C7'  # Sky blue
    highlight_color = '#059669'  # Emerald green
    colors = [highlight_color if i == best_idx else base_color for i in range(n)]
    
    bars = ax.bar(range(n), values, color=colors, edgecolor='#64748B', linewidth=0.5, width=0.75)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(value_format.format(val),
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=9, color=COLORS['text'], fontweight='bold')
    
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10, color=COLORS['text'])
    ax.set_ylabel(ylabel, fontsize=12, color=COLORS['text'], fontweight='bold')
    ax.set_title(title, fontsize=16, color=COLORS['text'], fontweight='bold', pad=20)
    
    # Styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['grid'])
    ax.spines['bottom'].set_color(COLORS['grid'])
    ax.tick_params(colors=COLORS['text'])
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, color=COLORS['grid'])
    ax.set_axisbelow(True)
    
    if ylim:
        ax.set_ylim(ylim)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"Saved: {output_path}")


def create_all_metric_charts(results: dict, output_dir: Path):
    """Create individual bar charts for each metric from the paper table."""
    strategies = [s for s in STRATEGY_ORDER if s in results['rating']]
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    
    # 1. Rating Accuracy (1 - MAE/9) * 100
    values = [(1 - results['rating'][s]['mae'] / 9) * 100 for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Rating Accuracy (%)',
        title='Rating Accuracy by Prompting Strategy',
        output_path=output_dir / 'metric_rating_accuracy.png',
        value_format='{:.1f}%',
        ylim=(78, 87),
    )
    
    # 2. Exact Match (%)
    values = [results['rating'][s]['exact_match_pct'] for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Exact Match (%)',
        title='Exact Match Rate by Prompting Strategy',
        output_path=output_dir / 'metric_exact_match.png',
        value_format='{:.1f}%',
        ylim=(20, 50),
    )
    
    # 3. Decision Accuracy (%)
    values = [results['rating'][s]['decision_accuracy_pct'] for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Decision Accuracy (%)',
        title='Decision Accuracy by Prompting Strategy',
        output_path=output_dir / 'metric_decision_accuracy.png',
        value_format='{:.1f}%',
        ylim=(35, 70),
    )
    
    # 4. Elo Rating
    values = [results['elo'].get(s, 1000) for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Elo Rating',
        title='Elo Rating by Prompting Strategy',
        output_path=output_dir / 'metric_elo.png',
        value_format='{:.0f}',
        ylim=(1450, 1580),
    )
    
    # 5. Quality (1-10)
    values = [results['quality'].get(s, {}).get('mean', 0) for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Quality Score (1-10)',
        title='Absolute Quality by Prompting Strategy',
        output_path=output_dir / 'metric_quality.png',
        value_format='{:.2f}',
        ylim=(6, 8),
    )
    
    # 6. Embedding Similarity
    values = [results['embedding'].get(s, {}).get('mean', 0) for s in strategies]
    create_metric_bar_chart(
        values, labels,
        ylabel='Embedding Similarity',
        title='Embedding Similarity by Prompting Strategy',
        output_path=output_dir / 'metric_embedding_sim.png',
        value_format='{:.3f}',
        ylim=(0.65, 0.72),
    )


def create_heatmap_chart(results: dict, output_path: Path):
    """Create heatmap of all metrics across strategies."""
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=COLORS['bg'])
    ax.set_facecolor(COLORS['bg'])
    
    strategies = [s for s in STRATEGY_ORDER if s in results['rating']]
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    
    # Build data matrix (all normalized to 0-1, higher is better)
    metric_names = ['Rating Acc\n(1-MAE/9)', 'Exact Match', 'Decision Acc', 
                    'Quality\n(1-10)', 'Embedding\nSimilarity']
    
    data = []
    for s in strategies:
        row = [
            1 - (results['rating'][s]['mae'] / 9),  # Rating Accuracy (paper formula)
            results['rating'][s]['exact_match_pct'] / 100,
            results['rating'][s]['decision_accuracy_pct'] / 100,
            results['quality'].get(s, {}).get('mean', 0) / 10,
            results['embedding'].get(s, {}).get('mean', 0),
        ]
        data.append(row)
    
    data = np.array(data)
    
    # Create heatmap - blues colormap for light mode
    im = ax.imshow(data, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=COLORS['text'])
    cbar.set_label('Score (normalized)', color=COLORS['text'], fontsize=11)
    
    # Add text annotations
    for i in range(len(strategies)):
        for j in range(len(metric_names)):
            val = data[i, j]
            text_color = 'white' if val > 0.55 else '#1E293B'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                    color=text_color, fontsize=9, fontweight='bold')
    
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, fontsize=11, color=COLORS['text'])
    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels(labels, fontsize=11, color=COLORS['text'])
    ax.set_title('Evaluation Metrics Heatmap\n(Higher = Better)', 
                 fontsize=16, color=COLORS['text'], fontweight='bold', pad=20)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = Path("/Users/mikhailandreev/code/tum/hottopics/review_gen_eval/outputs/_final_gpt_5_1_nano_full_20260115_144516")
    output_dir = results_dir / "results" / "slide_charts"
    output_dir.mkdir(exist_ok=True)
    
    print("Loading results...")
    results = load_results(results_dir)
    
    print("\nGenerating charts...")
    # Individual metric charts (one per metric from paper table)
    create_all_metric_charts(results, output_dir)
    
    # Multi-metric comparison charts
    create_multi_metric_chart(results, output_dir / "multi_metric.png")
    create_heatmap_chart(results, output_dir / "metrics_heatmap.png")
    
    print(f"\n✅ All charts saved to: {output_dir}")


if __name__ == "__main__":
    main()
