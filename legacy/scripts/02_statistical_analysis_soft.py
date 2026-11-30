import os
import re
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress Seaborn palette FutureWarnings
warnings.filterwarnings('ignore', category=FutureWarning)

# ==========================================
# 1. Load dataset and compute annotator-weighted soft hallucination rate
# ==========================================
data_path = "full_analysis_dataset.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found. Make sure the table exists.")

df = pd.read_csv(data_path)
print(f"--> Loaded dataset with {len(df)} samples.\n")

# Parse the soft_labels column
def parse_soft_labels(sl_str):
    if pd.isna(sl_str) or str(sl_str).strip() in ['[]', '']:
        return []
    pattern = r"\{'start':\s*(\d+),\s*'prob':\s*([\d\.]+),\s*'end':\s*(\d+)\}"
    matches = re.findall(pattern, str(sl_str))
    return [{'start': int(m[0]), 'prob': float(m[1]), 'end': int(m[2])} for m in matches]

def calc_soft_hallu_ratio(row):
    spans = parse_soft_labels(row['soft_labels'])
    t_len = len(str(row['model_output_text']))
    if t_len == 0:
        return 0.0
    # Accumulate: span length * annotator agreement probability
    weighted_chars = sum((s['end'] - s['start']) * s['prob'] for s in spans)
    return weighted_chars / t_len

# Compute new dependent variable: hallu_ratio_soft
df['hallu_ratio_soft'] = df.apply(calc_soft_hallu_ratio, axis=1)
print("--> Annotator-weighted soft hallucination rate (hallu_ratio_soft) computed.")
print(df['hallu_ratio_soft'].describe())
print()

# ==========================================
# 2. Task 2.1: tercile binning and ANOVA
# ==========================================
print("=" * 65)
print("[Task 2.1] Soft hallucination rate by views bin (Head / Torso / Tail)")
print("=" * 65)

df['pop_tertile'] = pd.qcut(df['views_30d'], q=3, labels=['Tail (Low)', 'Torso (Mid)', 'Head (High)'])
tertile_stats = df.groupby('pop_tertile', observed=False)['hallu_ratio_soft'].agg(['count', 'mean', 'median', 'std'])
print(tertile_stats)

tail = df[df['pop_tertile'] == 'Tail (Low)']['hallu_ratio_soft']
torso = df[df['pop_tertile'] == 'Torso (Mid)']['hallu_ratio_soft']
head = df[df['pop_tertile'] == 'Head (High)']['hallu_ratio_soft']

f_val, p_val = stats.f_oneway(tail, torso, head)
kw_val, kw_p = stats.kruskal(tail, torso, head)
print(f"\nOne-way ANOVA: F = {f_val:.2f}, p-value = {p_val:.4e}")
print(f"Kruskal-Wallis test (non-parametric): H = {kw_val:.2f}, p-value = {kw_p:.4e}\n")

# ==========================================
# 3. Task 2.2: global and per-language Spearman correlation
# ==========================================
print("=" * 65)
print("[Task 2.2] Global and per-language Spearman correlation (rho)")
print("=" * 65)

r_views, p_views = stats.spearmanr(df['log_views'], df['hallu_ratio_soft'])
r_size, p_size = stats.spearmanr(df['log_page_size'], df['hallu_ratio_soft'])
r_edits, p_edits = stats.spearmanr(df['log_edits'], df['hallu_ratio_soft'])

print(f"Global log(Views) vs soft hallu rate:    rho = {r_views:.4f} (p = {p_views:.4e})")
print(f"Global log(PageSize) vs soft hallu rate: rho = {r_size:.4f} (p = {p_size:.4e})")
print(f"Global log(Edits) vs soft hallu rate:    rho = {r_edits:.4f} (p = {p_edits:.4e})\n")

print("--- Per-language analysis (14 languages) ---")
lang_records = []
for lang, grp in df.groupby('lang'):
    r, p = stats.spearmanr(grp['log_views'], grp['hallu_ratio_soft'])
    lang_records.append({'Language': lang, 'Count': len(grp), 'rho': r, 'p-value': p, 'Significant (p<0.05)': p < 0.05})

lang_df = pd.DataFrame(lang_records).sort_values('rho')
print(lang_df.to_string(index=False))
print()

# ==========================================
# 4. Task 2.3: hierarchical regression
# ==========================================
print("=" * 65)
print("[Task 2.3] Hierarchical regression (annotator proportion as dependent variable)")
print("=" * 65)

# Model 1: baseline controls
m1 = smf.ols('hallu_ratio_soft ~ log_len + C(lang)', data=df).fit()
# Model 2: add views
m2 = smf.ols('hallu_ratio_soft ~ log_len + C(lang) + log_views', data=df).fit()
# Model 3: add all popularity variables
m3 = smf.ols('hallu_ratio_soft ~ log_len + C(lang) + log_views + log_edits + log_page_size', data=df).fit()

print(f"Model 1 (baseline controls) R^2: {m1.rsquared:.4f}, AIC: {m1.aic:.1f}")
print(f"Model 2 (+ views)            R^2: {m2.rsquared:.4f}, AIC: {m2.aic:.1f} | log_views coef: {m2.params['log_views']:.4f} (p = {m2.pvalues['log_views']:.4e})")
print(f"Model 3 (+ all popularity)   R^2: {m3.rsquared:.4f}, AIC: {m3.aic:.1f}")

anova_res = anova_lm(m1, m2)
print("\n--- Model 1 vs Model 2 (ANOVA F-test) ---")
print(f"F-statistic: {anova_res['F'].iloc[1]:.2f}, p-value: {anova_res['Pr(>F)'].iloc[1]:.4e}")
print("\nModel 2 coefficient table:")
print(m2.summary().tables[1])
print()

# ==========================================
# 5. Task 2.4: three-panel figure (saved under a separate name)
# ==========================================
print("=" * 65)
print("[Task 2.4] Plotting and exporting new figures (old figures kept)...")
print("=" * 65)

sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel A: box plot by bin
sns.boxplot(ax=axes[0], x='pop_tertile', y='hallu_ratio_soft', data=df, palette='Blues_d', width=0.5)
axes[0].set_title(f'A. Soft Hallucination Ratio across Popularity Tiers\n(ANOVA p = {p_val:.2e})', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Wikipedia Popularity Tier (30-day Pageviews)', fontsize=10)
axes[0].set_ylabel('Soft Hallu Ratio (Weighted by Annotator %)', fontsize=10)

means = df.groupby('pop_tertile', observed=False)['hallu_ratio_soft'].mean().values
for i, mean_val in enumerate(means):
    axes[0].text(i, mean_val + 0.03, f'Mean: {mean_val:.1%}', horizontalalignment='center', color='darkblue', fontweight='bold')

# Panel B: scatter with trend fit
sns.regplot(ax=axes[1], x='log_views', y='hallu_ratio_soft', data=df,
            scatter_kws={'alpha': 0.15, 'color': '#2b5c8f', 's': 20},
            line_kws={'color': '#d9534f', 'linewidth': 2.5})
axes[1].set_title(f'B. Overall Correlation: log(Views) vs. Soft Hallu Ratio\n(rho = {r_views:.3f}, p = {p_views:.2e})', fontsize=12, fontweight='bold')
axes[1].set_xlabel('log(30-day Pageviews + 1)', fontsize=10)
axes[1].set_ylabel('Soft Hallucination Ratio', fontsize=10)

# Panel C: per-language bar chart
colors = ['#d9534f' if s else '#6baed6' for s in lang_df['Significant (p<0.05)']]
axes[2].barh(lang_df['Language'], lang_df['rho'], color=colors, height=0.65)
axes[2].axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes[2].set_title('C. Spearman Correlation by Language\n(Red: p < 0.05)', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Spearman Correlation (rho)', fontsize=10)
axes[2].set_ylabel('Language Code', fontsize=10)

plt.tight_layout()

# Save with _soft suffix so the old figure is not overwritten
output_img = "popularity_hallucination_results_soft.png"
plt.savefig(output_img, dpi=300)
plt.close()

print(f"--> New figure saved to: {output_img} (old figure unchanged)")
print("Soft hallucination rate analysis completed.")