import os
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

data_path = "full_analysis_dataset.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found. Make sure the table exists.")

df = pd.read_csv(data_path)

feature_map = {
    'log_page_length': 'Page Length',
    'log_outlinks': 'Outlinks',
    'log_extlinks': 'Extlinks',
    'log_inlinks': 'Inlinks',
    'log_views': 'Views (30d)',
    'log_edits': 'Edits (30d)'
}
features = {k: v for k, v in feature_map.items() if k in df.columns}

# 1. Global correlation data
global_comp_data = []
for col, name in features.items():
    rho_char, _ = stats.spearmanr(df[col], df['hallu_ratio'])
    rho_soft, _ = stats.spearmanr(df[col], df['hallu_ratio_soft'])
    global_comp_data.append({'Feature': name, 'Metric': 'hallu_ratio_char', 'Rho': rho_char})
    global_comp_data.append({'Feature': name, 'Metric': 'hallu_ratio_soft', 'Rho': rho_soft})
global_df = pd.DataFrame(global_comp_data)

# 2. Tercile bin data
top_features = {
    'log_views': 'Views (30d)',
    'log_page_length': 'Page Length',
    'log_inlinks': 'Inlinks'
}
tertile_comp_data = []
for col, feat_name in top_features.items():
    if col in df.columns:
        tertile_col = f'{col}_tertile'
        df[tertile_col] = pd.qcut(df[col], q=3, labels=['Tail (Low)', 'Torso (Mid)', 'Head (High)'])
        for tier in ['Tail (Low)', 'Torso (Mid)', 'Head (High)']:
            sub_df = df[df[tertile_col] == tier]
            tertile_comp_data.append({'Feature': feat_name, 'Tier': tier, 'Metric': 'hallu_ratio_char', 'Mean': sub_df['hallu_ratio'].mean()})
            tertile_comp_data.append({'Feature': feat_name, 'Tier': tier, 'Metric': 'hallu_ratio_soft', 'Mean': sub_df['hallu_ratio_soft'].mean()})
tertile_df = pd.DataFrame(tertile_comp_data)

# 3. Plotting
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# --- Panel A: global correlations, paired horizontal bars (legend lower left, with value labels) ---
fig, axes = plt.subplots(1, 1, figsize=(9, 6))
ax = sns.barplot(
    data=global_df, x='Rho', y='Feature', hue='Metric',
    palette={'hallu_ratio_char': '#2b5c8f', 'hallu_ratio_soft': '#74a9cf'},
    ax=axes, edgecolor='black', linewidth=0.6
)
axes.axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes.set_title('A. Global Correlation: hallu_ratio_char vs. hallu_ratio_soft\n(Spearman rho Comparison)', fontweight='bold', fontsize=11)
axes.set_xlabel("Spearman's rho", fontsize=10)
axes.set_ylabel("Metadata Feature", fontsize=10)

# Move legend to lower left
axes.legend(title='Metric Definition', loc='lower left')

# Add value labels (2 decimals) at the end of each horizontal bar
for p in ax.patches:
    width = p.get_width()
    if width != 0 and not np.isnan(width):
        # Text position (offset left for negatives, right for positives)
        offset = -0.012 if width < 0 else 0.003
        ax.text(
            width + offset, p.get_y() + p.get_height() / 2.,
            f"{width:.2f}",
            ha='right' if width < 0 else 'left',
            va='center',
            fontsize=8,
            fontweight='bold',
            color='black'
        )

plt.tight_layout()
fig.savefig("global_correlation_dual_metric_comparison.png", dpi=300)
plt.close(fig)

# --- Panel B: tercile bin means, paired bars (catplot facets with percentage labels) ---
g = sns.catplot(
    data=tertile_df, kind='bar',
    x='Tier', y='Mean', hue='Metric', col='Feature',
    palette={'hallu_ratio_char': '#2b5c8f', 'hallu_ratio_soft': '#74a9cf'},
    height=4.5, aspect=0.8, edgecolor='black', linewidth=0.6
)
g.set_axis_labels("Popularity Tier", "Mean Hallucination Ratio")
g.set_titles(col_template="{col_name}")
g.set(ylim=(0, 0.55))
g._legend.set_title("Metric Definition")
# Place subplot legend at lower left (or upper-left empty area)
g._legend.set_bbox_to_anchor((0.15, 0.25))

g.fig.subplots_adjust(top=0.8)
g.fig.suptitle('B. Mean Hallucination Ratio across Tiers (char vs. soft)', fontweight='bold', fontsize=12)

# Add percentage labels (2 decimals) on top of each bar
for ax_sub in g.axes.flat:
    for p in ax_sub.patches:
        h = p.get_height()
        if h > 0 and not np.isnan(h):
            ax_sub.text(
                p.get_x() + p.get_width() / 2., h + 0.01,
                f"{h*100:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight='bold'
            )

g.savefig("tertile_tier_dual_metric_comparison.png", dpi=300)
plt.close()

print("--> Updated. Legend moved to lower left; all bars labeled with values (2 decimals):")
print("    1. global_correlation_dual_metric_comparison.png")
print("    2. tertile_tier_dual_metric_comparison.png")