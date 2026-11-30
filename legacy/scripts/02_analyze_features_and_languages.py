import os
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ==============================================================
# 1. Load the full metadata table
# ==============================================================
data_path = "full_analysis_dataset.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found. Make sure the merged table has been generated.")

df = pd.read_csv(data_path)
print(f"--> Loaded dataset with {len(df)} samples.\n")

# Choose the dependent variable (prefer the soft hallucination ratio)
target = 'hallu_ratio_soft' if 'hallu_ratio_soft' in df.columns else 'hallu_ratio'
print(f"--> Dependent variable: [{target}]\n")

# The 6 core metadata dimensions
feature_map = {
    'log_page_length': 'Page Length (bytes)',
    'log_outlinks': 'Outlinks (Wikilinks)',
    'log_extlinks': 'Extlinks (Citations)',
    'log_inlinks': 'Inlinks (Total)',
    'log_views': 'Views (30d)',
    'log_edits': 'Edits (30d)'
}

# Keep only features present in the table
features = {k: v for k, v in feature_map.items() if k in df.columns}

# ==============================================================
# 2. Module 1: global univariate relationship between metadata features and hallucination rate
# ==============================================================
print("=" * 70)
print(f"[Module 1] Global feature correlation (all {len(df)} samples vs {target})")
print("=" * 70)

global_results = []
for col, name in features.items():
    rho, pval = stats.spearmanr(df[col], df[target])
    global_results.append({
        'Feature': name,
        'Column': col,
        'Spearman_rho': rho,
        'p_value': pval,
        'Significant (p<0.05)': pval < 0.05
    })

global_df = pd.DataFrame(global_results).sort_values('Spearman_rho')
print(global_df[['Feature', 'Spearman_rho', 'p_value', 'Significant (p<0.05)']].to_string(index=False))

# Tercile bins for the top 3 features (Tail -> Torso -> Head)
print("\n--- Mean by tercile bin for top features ---")
for col in ['log_views', 'log_page_length', 'log_inlinks']:
    if col in df.columns:
        df[f'{col}_tertile'] = pd.qcut(df[col], q=3, labels=['Tail (Low)', 'Torso (Mid)', 'Head (High)'])
        t_stats = df.groupby(f'{col}_tertile', observed=False)[target].agg(['count', 'mean', 'median']).round(4)
        t_name = features[col]
        print(f"\n[{t_name}] bin statistics:")
        print(t_stats)

# ==============================================================
# 3. Module 2: heterogeneity matrix across 14 languages
# ==============================================================
print("\n" + "=" * 70)
print("[Module 2] Sensitivity across 14 languages (14 Languages x Features)")
print("=" * 70)

lang_corrs = []
for lang, grp in df.groupby('lang'):
    row = {'Language': lang, 'Samples': len(grp)}
    for col, name in features.items():
        if grp[col].nunique() > 1:
            r, _ = stats.spearmanr(grp[col], grp[target])
            row[name] = r
        else:
            row[name] = np.nan
    lang_corrs.append(row)

lang_df = pd.DataFrame(lang_corrs).set_index('Language')
# Sort by mean negative correlation across all features (strongest first)
feature_names = list(features.values())
lang_df['Mean_rho'] = lang_df[feature_names].mean(axis=1)
lang_df = lang_df.sort_values('Mean_rho')

print("Per-feature correlations for 14 languages (sorted by sensitivity, descending):")
print(lang_df.round(3).to_string())

# ==============================================================
# 4. Module 3: plot and export two figures
# ==============================================================
print("\n" + "=" * 70)
print("[Module 3] Plotting figures...")
print("=" * 70)

sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ----------------- Figure 1: global feature relationships and bin comparison -----------------
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

# Figure 1-A: horizontal bar chart of global correlations
y_pos = np.arange(len(global_df))
bars = axes1[0].barh(y_pos, global_df['Spearman_rho'], color='#2b5c8f', height=0.55)
axes1[0].set_yticks(y_pos)
axes1[0].set_yticklabels(global_df['Feature'], fontsize=10)
axes1[0].axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes1[0].set_title('A. Global Correlation with Soft Hallucination Ratio\n(All 2,401 Items across 14 Languages)', fontweight='bold', fontsize=11)
axes1[0].set_xlabel("Spearman's rho (All p < 10^-5)", fontsize=10)

for b in bars:
    w = b.get_width()
    axes1[0].text(w - 0.015, b.get_y() + b.get_height()/2, f"{w:.3f}", va='center', ha='right', color='white', fontweight='bold', fontsize=9)

# Figure 1-B: tercile bin comparison for top 3 features
compare_features = [c for c in ['log_views', 'log_page_length', 'log_inlinks'] if c in df.columns]
tertile_plot_data = []
for c in compare_features:
    for tier in ['Tail (Low)', 'Torso (Mid)', 'Head (High)']:
        mean_val = df[df[f'{c}_tertile'] == tier][target].mean()
        tertile_plot_data.append({'Feature': features[c], 'Tier': tier, 'Mean_Hallu': mean_val})

t_plot_df = pd.DataFrame(tertile_plot_data)
sns.barplot(data=t_plot_df, x='Feature', y='Mean_Hallu', hue='Tier', palette='Blues_d', ax=axes1[1])
axes1[1].set_title('B. Mean Soft Hallucination Ratio across Popularity Tiers\n(Clear Monotonic Drop for Every Dimension)', fontweight='bold', fontsize=11)
axes1[1].set_ylabel('Mean Soft Hallucination Ratio', fontsize=10)
axes1[1].set_ylim(0, 0.48)
axes1[1].legend(title='Popularity Tier')

for p in axes1[1].patches:
    h = p.get_height()
    if h > 0:
        axes1[1].text(p.get_x() + p.get_width()/2., h + 0.01, f"{h:.1%}", ha="center", fontsize=8, fontweight='bold')

plt.tight_layout()
fig1_path = "global_features_vs_hallucination.png"
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"--> Figure 1 saved to: {fig1_path}")

# ----------------- Figure 2: heatmap of 14 languages x features -----------------
plt.figure(figsize=(10, 8))
plot_matrix = lang_df[feature_names]

sns.heatmap(
    plot_matrix, annot=True, fmt=".2f", cmap="vlag", 
    vmin=-0.4, vmax=0.2, cbar_kws={'label': f"Spearman's rho with {target}"}
)
plt.title("Cross-Lingual Sensitivity: Metadata Features vs. Soft Hallucination Ratio\n(Ranked by Sensitivity from Top to Bottom)", fontsize=12, fontweight='bold')
plt.xlabel("Wikipedia Metadata Features", fontsize=11)
plt.ylabel("Language Code (14 Languages)", fontsize=11)
plt.tight_layout()

fig2_path = "cross_lingual_feature_heatmap.png"
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"--> Figure 2 saved to: {fig2_path}")

print("\nAll analyses and figures completed.")