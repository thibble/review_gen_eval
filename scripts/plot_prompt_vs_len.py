import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

OUTPUT_DIR = Path("review_gen_eval/outputs/_final_gpt_5_1_nano_full_20260115_144516/results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Data from the table
data = [
    # Zero-Shot (Oranges)
    {"label": "ZS", "prompt": 5496, "review": 946, "group": "ZS", "color": "#e6550d"}, 
    {"label": "ZS + Role", "prompt": 5527, "review": 1112, "group": "ZS", "color": "#fd8d3c"},
    {"label": "ZS + Role + CoT", "prompt": 5584, "review": 1368, "group": "ZS", "color": "#fdae6b"},
    {"label": "ZS + ICLR", "prompt": 6038, "review": 988, "group": "ZS", "color": "#fdd0a2"},
    {"label": "ZS + ICLR + CoT", "prompt": 6095, "review": 1213, "group": "ZS", "color": "#d94801"}, 

    # Few-Shot (Purples/Blues)
    {"label": "FS", "prompt": 6337, "review": 959, "group": "FS", "color": "#54278f"},
    {"label": "FS + CoT", "prompt": 6394, "review": 1280, "group": "FS", "color": "#756bb1"},
    {"label": "FS + Role", "prompt": 6368, "review": 1057, "group": "FS", "color": "#9e9ac8"},
    {"label": "FS + Role + CoT", "prompt": 6425, "review": 1368, "group": "FS", "color": "#bcbddc"},
    {"label": "FS + ICLR", "prompt": 12014, "review": 986, "group": "FS", "color": "#08519c"},
    {"label": "FS + ICLR + CoT", "prompt": 12071, "review": 1210, "group": "FS", "color": "#3182bd"},
    {"label": "FS Full-Text", "prompt": 11497, "review": 951, "group": "FS", "color": "#6baed6"},
]

fig, ax = plt.subplots(figsize=(8, 6))

# Plot points
for item in data:
    ax.scatter(
        item["prompt"], 
        item["review"], 
        c=item["color"], 
        label=item["label"],
        s=100,
        alpha=0.8,
        edgecolor='w',
        linewidth=0.5
    )

# Add grid
ax.grid(True, linestyle='--', alpha=0.3)

# Labels
ax.set_xlabel("Average Prompt Length (words)")
ax.set_ylabel("Average Review Length (words)")
ax.set_title("Prompt Length vs. Generated Review Length")

# Legend
# Create a custom legend to group them or just list them all
# Since there are many, let's put it outside
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

plt.tight_layout()

output_path = OUTPUT_DIR / "prompt_vs_review_len.pdf"
plt.savefig(output_path, bbox_inches='tight', dpi=300)
print(f"Saved plot to {output_path}")
