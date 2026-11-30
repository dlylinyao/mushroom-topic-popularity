import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Load the cleaned dataset from step 1
# ==========================================
data_path = "full_analysis_dataset.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found. Run the step 1 script first.")

df = pd.read_csv(data_path)
print(f"--> Loaded dataset with {len(df)} samples.\n")

# ==========================================
# 2. Task 2.1: tercile binning and ANOVA
# ==========================================
print("=" * 60)
print("[Task 2.1] Hallucination rate by global popularity bin (Head / Torso / Tail)")
print("=" * 60)

# Split samples into top / middle / bottom 33% by 30-day views
df['pop_tertile'] = pd.qcut(df['views_30d'], q=3, labels=['Tail (Low)', 'Torso (Mid)', 'Head (High)'])
tertile_stats = df.groupby('pop_tertile', observed=False)['hallu_ratio'].agg(['count', 'mean', 'median', 'std'])
print(tertile_stats)

tail = df[df['pop_tertile'] == 'Tail (Low)']['hallu_ratio']
torso = df[df['pop_tertile'] == 'Torso (Mid)']['hallu_ratio']
head = df[df['pop_tertile'] == 'Head (High)']['hallu_ratio']

f_val, p_val = stats.f_oneway(tail, torso, head)
kw_val, kw_p = stats.kruskal(tail, torso, head)
print(f"\nOne-way ANOVA: F = {f_val:.2f}, p-value = {p_val:.4e}")
print(f"Kruskal-Wallis test (non-parametric): H = {kw_val:.2f}, p-value = {kw_p:.4e}\n")

# ==========================================
# 3. Task 2.2: global and per-language Spearman correlation
# ==========================================
print("=" * 60)
print("[Task 2.2] Global and per-language Spearman correlation (rho)")
print("=" * 60)

r_views, p_views = stats.spearmanr(df['log_views'], df['hallu_ratio'])
r_size, p_size = stats.spearmanr(df['log_page_size'], df['hallu_ratio'])
r_edits, p_edits = stats.spearmanr(df['log_edits'], df['hallu_ratio'])

print(f"Global log(Views) vs hallu rate:    rho = {r_views:.4f} (p = {p_views:.4e})")
print(f"Global log(PageSize) vs hallu rate: rho = {r_size:.4f} (p = {p_size:.4e})")
print(f"Global log(Edits) vs hallu rate:    rho = {r_edits:.4f} (p = {p_edits:.4e})\n")

print("--- Per-language analysis (14 languages) ---")
lang_records = []
for lang, grp in df.groupby('lang'):
    r, p = stats.spearmanr(grp['log_views'], grp['hallu_ratio'])
    lang_records.append({'Language': lang, 'Count': len(grp), 'rho': r, 'p-value': p, 'Significant (p<0.05)': p < 0.05})

lang_df = pd.DataFrame(lang_records).sort_values('rho')
print(lang_df.to_string(index=False))
print()

# ==========================================
# 4. Task 2.3: hierarchical nested OLS regression and incremental model tests
# ==========================================
print("=" * 60)
print("[Task 2.3] Hierarchical regression (controlling for length and language)")
print("=" * 60)

# Model 1: controls only (output length and language)
m1 = smf.ols('hallu_ratio ~ log_len + C(lang)', data=df).fit()
# Model 2: add main predictor log_views
m2 = smf.ols('hallu_ratio ~ log_len + C(lang) + log_views', data=df).fit()
# Model 3: add edits and page size
m3 = smf.ols('hallu_ratio ~ log_len + C(lang) + log_views + log_edits + log_page_size', data=df).fit()

print(f"Model 1 (baseline controls) R^2: {m1.rsquared:.4f}, AIC: {m1.aic:.1f}")
print(f"Model 2 (+ views)            R^2: {m2.rsquared:.4f}, AIC: {m2.aic:.1f} | log_views coef: {m2.params['log_views']:.4f} (p = {m2.pvalues['log_views']:.4e})")
print(f"Model 3 (+ all popularity)   R^2: {m3.rsquared:.4f}, AIC: {m3.aic:.1f}")

# ANOVA test of improvement from Model 1 -> Model 2
anova_res = anova_lm(m1, m2)
print("\n--- Model 1 vs Model 2 (ANOVA F-test) ---")
print(f"F-statistic: {anova_res['F'].iloc[1]:.2f}, p-value: {anova_res['Pr(>F)'].iloc[1]:.4e}")
print("\nModel 2 coefficient table:")
print(m2.summary().tables[1])
print()

# ==========================================
# 5. Task 2.4: three-panel figure
# ==========================================
print("=" * 60)
print("[Task 2.4] Plotting and exporting figures...")
print("=" * 60)

sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel A: box plot by bin
sns.boxplot(ax=axes[0], x='pop_tertile', y='hallu_ratio', data=df, palette='Blues_d', width=0.5)
axes[0].set_title(f'A. Hallucination Ratio across Popularity Tiers\n(ANOVA p = {p_val:.2e})', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Wikipedia Popularity Tier (30-day Pageviews)', fontsize=10)
axes[0].set_ylabel('Hallucination Ratio (Spans / Total Chars)', fontsize=10)

means = df.groupby('pop_tertile', observed=False)['hallu_ratio'].mean().values
for i, mean_val in enumerate(means):
    axes[0].text(i, mean_val + 0.03, f'Mean: {mean_val:.1%}', horizontalalignment='center', color='darkblue', fontweight='bold')

# Panel B: scatter with trend fit
sns.regplot(ax=axes[1], x='log_views', y='hallu_ratio', data=df,
            scatter_kws={'alpha': 0.15, 'color': '#2b5c8f', 's': 20},
            line_kws={'color': '#d9534f', 'linewidth': 2.5})
axes[1].set_title(f'B. Overall Correlation: log(Views) vs. Hallu Ratio\n(rho = {r_views:.3f}, p = {p_views:.2e})', fontsize=12, fontweight='bold')
axes[1].set_xlabel('log(30-day Pageviews + 1)', fontsize=10)
axes[1].set_ylabel('Hallucination Ratio', fontsize=10)

# Panel C: per-language bar chart
colors = ['#d9534f' if s else '#6baed6' for s in lang_df['Significant (p<0.05)']]
axes[2].barh(lang_df['Language'], lang_df['rho'], color=colors, height=0.65)
axes[2].axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes[2].set_title('C. Spearman Correlation by Language\n(Red: p < 0.05)', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Spearman Correlation (rho)', fontsize=10)
axes[2].set_ylabel('Language Code', fontsize=10)

plt.tight_layout()
output_img = "popularity_hallucination_results.png"
plt.savefig(output_img, dpi=300)
plt.close()

print(f"--> Figure saved to: {output_img}")
print("Step 2 statistical analysis completed.")