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

# The table stores hallu_ratio; map it to a clearer display name for analysis
# Display name for hallu_ratio is changed to hallu_ratio_char
target_definitions = {
    'Char_Ratio_Hard': 'hallu_ratio',          # internal column name unchanged
    'Ann_Proportion_Soft': 'hallu_ratio_soft'
}

# Check that these columns exist in the table
for name, target in target_definitions.items():
    if target not in df.columns:
        raise ValueError(f"Dependent variable column '{target}' not found in table. Check the table structure.")

# The 6 core metadata dimensions
feature_map = {
    'log_page_length': 'Page Length (bytes)',
    'log_outlinks': 'Outlinks (Wikilinks)',
    'log_extlinks': 'Extlinks (Citations)',
    'log_inlinks': 'Inlinks (Total)',
    'log_views': 'Views (30d)',
    'log_edits': 'Edits (30d)'
}
features = {k: v for k, v in feature_map.items() if k in df.columns}
feature_names = list(features.values())

# ==============================================================
# 2. Run the full analysis and plots for each of the two definitions
# ==============================================================
for def_name, target in target_definitions.items():
    # For Char_Ratio_Hard, show hallu_ratio_char as the display name in figures
    display_name = "hallu_ratio_char" if def_name == 'Char_Ratio_Hard' else target

    print("=" * 70)
    print(f"[Parallel analysis] Dependent variable definition: {def_name} ({display_name})")
    print("=" * 70)

    # --- Module 1: global univariate relationship with the current hallucination rate ---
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

    # Mean by tercile bin for top features
    for col in ['log_views', 'log_page_length', 'log_inlinks']:
        if col in df.columns:
            tertile_col_name = f'{col}_tertile_{def_name}'
            df[tertile_col_name] = pd.qcut(df[col], q=3, labels=['Tail (Low)', 'Torso (Mid)', 'Head (High)'])

    # --- Module 2: heterogeneity matrix across 14 languages ---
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
    lang_df['Mean_rho'] = lang_df[feature_names].mean(axis=1)
    lang_df = lang_df.sort_values('Mean_rho')

    # --- Module 3: plot and export two figures for this definition ---
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    # Figure 1: global feature relationships and bin comparison
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

    y_pos = np.arange(len(global_df))
    bars = axes1[0].barh(y_pos, global_df['Spearman_rho'], color='#2b5c8f', height=0.55)
    axes1[0].set_yticks(y_pos)
    axes1[0].set_yticklabels(global_df['Feature'], fontsize=10)
    axes1[0].axvline(0, color='gray', linestyle='--', linewidth=0.8)
    axes1[0].set_title(f'A. Global Correlation ({display_name})\n(All 2,401 Items across 14 Languages)', fontweight='bold', fontsize=11)
    axes1[0].set_xlabel("Spearman's rho", fontsize=10)

    for b in bars:
        w = b.get_width()
        axes1[0].text(w - 0.015, b.get_y() + b.get_height()/2, f"{w:.3f}", va='center', ha='right', color='white', fontweight='bold', fontsize=9)

    compare_features = [c for c in ['log_views', 'log_page_length', 'log_inlinks'] if c in df.columns]
    tertile_plot_data = []
    for c in compare_features:
        for tier in ['Tail (Low)', 'Torso (Mid)', 'Head (High)']:
            mean_val = df[df[f'{c}_tertile_{def_name}'] == tier][target].mean()
            tertile_plot_data.append({'Feature': features[c], 'Tier': tier, 'Mean_Hallu': mean_val})

    t_plot_df = pd.DataFrame(tertile_plot_data)
    sns.barplot(data=t_plot_df, x='Feature', y='Mean_Hallu', hue='Tier', palette='Blues_d', ax=axes1[1])
    axes1[1].set_title(f'B. Mean Hallu Ratio across Popularity Tiers\n({display_name})', fontweight='bold', fontsize=11)
    axes1[1].set_ylabel('Mean Hallucination Ratio', fontsize=10)
    axes1[1].set_ylim(0, 0.48)
    
    # Move legend to lower left to avoid covering percentage labels
    axes1[1].legend(title='Popularity Tier', loc='lower left')

    for p in axes1[1].patches:
        h = p.get_height()
        if h > 0:
            axes1[1].text(p.get_x() + p.get_width()/2., h + 0.01, f"{h:.1%}", ha="center", fontsize=8, fontweight='bold')

    plt.tight_layout()
    fig1_path = f"global_features_vs_hallucination_{def_name}.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()

    # Figure 2: heatmap of 14 languages x features
    plt.figure(figsize=(10, 8))
    plot_matrix = lang_df[feature_names]

    sns.heatmap(
        plot_matrix, annot=True, fmt=".2f", cmap="vlag", 
        vmin=-0.4, vmax=0.2, cbar_kws={'label': f"Spearman's rho with {display_name}"}
    )
    plt.title(f"Cross-Lingual Sensitivity: Metadata vs. {display_name}\n(Ranked by Sensitivity from Top to Bottom)", fontsize=12, fontweight='bold')
    plt.xlabel("Wikipedia Metadata Features", fontsize=11)
    plt.ylabel("Language Code (14 Languages)", fontsize=11)
    plt.tight_layout()

    fig2_path = f"cross_lingual_feature_heatmap_{def_name}.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()

    print(f"--> [{display_name}] figures generated:\n    - {fig1_path}\n    - {fig2_path}\n")

print("=" * 70)
print("[Done] Legend moved to lower left; character definition displayed as hallu_ratio_char.")
print("=" * 70)