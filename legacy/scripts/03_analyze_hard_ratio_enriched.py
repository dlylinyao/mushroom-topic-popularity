import os
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ==============================================================
# 1. Load the merged analysis table
# ==============================================================
data_path = "full_analysis_dataset.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found. Make sure the dataset exists.")

df = pd.read_csv(data_path)
print(f"--> Loaded dataset with {len(df)} samples.\n")

# Dependent variable: character-based hard hallucination ratio (Proportion of characters)
target = 'hallu_ratio'
print(f"--> Dependent variable: [{target} (Proportion of characters)]\n")

# The 6 core metadata dimensions
feature_map = {
    'log_page_length': 'Page Length (bytes)',
    'log_outlinks': 'Outlinks (Wikilinks)',
    'log_extlinks': 'Extlinks (Citations)',
    'log_inlinks': 'Inlinks (Total)',
    'log_views': 'Views (30d)',
    'log_edits': 'Edits (30d)'
}

# Ensure log-transformed columns exist
for col in ['views_30d', 'edits_30d', 'inlinks_all', 'outlinks_count', 'extlinks_count', 'page_length_bytes']:
    if col in df.columns:
        df[f'log_{col.replace("_bytes", "").replace("_count", "").replace("_all", "")}'] = np.log1p(df[col])
# Backward compatibility with old column names
if 'log_page_size' in df.columns and 'log_page_length' not in df.columns:
    df['log_page_length'] = df['log_page_size']

features = {k: v for k, v in feature_map.items() if k in df.columns}

# ==============================================================
# 2. Module 1: global univariate correlation of features with character-ratio hallucination rate
# ==============================================================
print("=" * 70)
print(f"[Module 1] Global feature correlation (all samples vs {target})")
print("=" * 70)

global_results = []
for col, name in features.items():
    rho, pval = stats.spearmanr(df[col], df[target])
    global_results.append({
        'Feature': name,
        'Spearman_rho': rho,
        'p_value': pval,
        'Significant (p<0.05)': pval < 0.05
    })

global_df = pd.DataFrame(global_results).sort_values('Spearman_rho')
print(global_df.to_string(index=False))

# ==============================================================
# 3. Module 2: heterogeneity matrix across 14 languages (character ratio)
# ==============================================================
print("\n" + "=" * 70)
print("[Module 2] Per-feature sensitivity across 14 languages (Proportion of Characters)")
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
feature_names = list(features.values())
lang_df['Mean_rho'] = lang_df[feature_names].mean(axis=1)
lang_df = lang_df.sort_values('Mean_rho')

print("Per-feature correlations for 14 languages (character ratio):")
print(lang_df.round(3).to_string())

# ==============================================================
# 4. Module 3: plot and export character-ratio heatmap
# ==============================================================
print("\n" + "=" * 70)
print("[Module 3] Plotting and exporting character-ratio heatmap...")
print("=" * 70)

plt.figure(figsize=(10, 8))
plot_matrix = lang_df[feature_names]

sns.heatmap(
    plot_matrix, annot=True, fmt=".2f", cmap="vlag", 
    vmin=-0.4, vmax=0.2, cbar_kws={'label': f"Spearman's rho with {target} (Char Ratio)"}
)
plt.title(f"Cross-Lingual Sensitivity: Metadata vs. Hallucination Ratio (Proportion of Characters)\n(Ranked by Sensitivity from Top to Bottom)", fontsize=11, fontweight='bold')
plt.xlabel("Wikipedia Metadata Features", fontsize=11)
plt.ylabel("Language Code (14 Languages)", fontsize=11)
plt.tight_layout()

output_img = "cross_lingual_feature_heatmap_hard.png"
plt.savefig(output_img, dpi=300)
plt.close()

print(f"--> New figure saved to: {output_img} (soft-label figure not overwritten)")
print("Character-ratio metadata analysis completed.")