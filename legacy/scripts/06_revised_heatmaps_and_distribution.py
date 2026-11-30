import os
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")  # set BEFORE creating any figure

DATA_PATH = "full_analysis_dataset.csv"
OUT_DIR = "."
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found")

df = pd.read_csv(DATA_PATH)

feature_map = {
    "log_page_length": "Page Length (bytes)",
    "log_outlinks": "Outlinks (Wikilinks)",
    "log_extlinks": "Extlinks (Citations)",
    "log_inlinks": "Inlinks (Total)",
    "log_views": "Views (30d)",
    "log_edits": "Edits (30d)",
}
features = {k: v for k, v in feature_map.items() if k in df.columns}
feature_names = list(features.values())

targets = {
    "Char_Ratio_Hard": "hallu_ratio",
    "Ann_Proportion_Soft": "hallu_ratio_soft",
}

# ======================================================================
# 1. Heatmaps: centered colour bar (-0.5, 0.5) + Bonferroni-masked cells
#    Correction family = all tests in the figure (languages x features)
# ======================================================================
print("Generating heatmaps...")
n_langs = df["lang"].nunique()
n_tests = n_langs * len(features)          # e.g. 14 x 6 = 84
alpha_corr = 0.05 / n_tests

for label, target_col in targets.items():
    corr_rows, pval_rows = {}, {}
    for lang, grp in df.groupby("lang"):
        corr_rows[lang], pval_rows[lang] = {}, {}
        for col, name in features.items():
            if grp[col].nunique() > 1 and grp[target_col].nunique() > 1:
                r, p = stats.spearmanr(grp[col], grp[target_col])
            else:
                r, p = np.nan, 1.0
            corr_rows[lang][name], pval_rows[lang][name] = r, p

    corr_df = pd.DataFrame(corr_rows).T[feature_names]
    pval_df = pd.DataFrame(pval_rows).T[feature_names]

    # sort languages by mean rho (most negative at the top)
    order = corr_df.mean(axis=1).sort_values().index
    corr_df, pval_df = corr_df.loc[order], pval_df.loc[order]

    mask = (pval_df >= alpha_corr) | corr_df.isna()   # hide non-significant cells
    n_sig = int((~mask).sum().sum())

    fig, ax = plt.subplots(figsize=(10, 8))
    # light-grey background so masked cells look intentional, not like holes
    sns.heatmap(
        np.zeros(corr_df.shape), cmap=sns.color_palette(["#f0f0f0"]),
        cbar=False, linewidths=0.5, linecolor="white", ax=ax,
        xticklabels=False, yticklabels=False,
    )
    sns.heatmap(
        corr_df, mask=mask, annot=True, fmt=".2f", annot_kws={"fontsize": 8},
        cmap="vlag", vmin=-0.5, vmax=0.5, center=0.0,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": f"Spearman's rho with {target_col}"}, ax=ax,
    )
    ax.set_title(
        f"Cross-Lingual Sensitivity: Metadata vs. {target_col}\n"
        f"Only cells with p < 0.05/{n_tests} = {alpha_corr:.1e} shown "
        f"(Bonferroni, {n_sig}/{n_tests} significant)",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Wikipedia Metadata Features", fontsize=10)
    ax.set_ylabel(f"Language Code ({n_langs} Languages)", fontsize=10)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"heatmap_{label}.png"), dpi=300)
    plt.close()

# ======================================================================
# 2. Scatter plots (pooled over languages) + binned trend with 95% CI
# ======================================================================
print("Generating scatter plots...")
core_plot_features = [
    ("log_page_length", "Page Length (log bytes)"),
    ("log_views", "Views (log 30d)"),
    ("log_inlinks", "Inlinks (log count)"),
]


def fmt_p(p):
    return "p < 1e-300" if p == 0 else f"p = {p:.1e}"


def binned_trend(x, y, q=10):
    """Mean of y per x-quantile bin, with 95% CI (1.96 * SEM)."""
    bins = pd.qcut(x, q=q, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y}).groupby(bins, observed=True)
    out = g.agg(x=("x", "median"), y=("y", "mean"), sem=("y", "sem"))
    out["lo"], out["hi"] = out["y"] - 1.96 * out["sem"], out["y"] + 1.96 * out["sem"]
    return out


fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for row_idx, (label, target_col) in enumerate(targets.items()):
    for col_idx, (feat_col, feat_title) in enumerate(core_plot_features):
        ax = axes[row_idx, col_idx]
        ax.scatter(df[feat_col], df[target_col], alpha=0.12, s=8, color="#4a6fa5")
        t = binned_trend(df[feat_col], df[target_col])
        ax.fill_between(t["x"], t["lo"], t["hi"], color="#d95f02", alpha=0.25)
        ax.plot(t["x"], t["y"], color="#b34700", linewidth=2.8, marker="o", ms=5)

        lo, hi = df[feat_col].quantile([0.005, 0.995])   # ignore extreme outliers on x
        ax.set_xlim(lo - 0.2, hi + 0.2)
        ax.set_ylim(-0.02, 1.02)

        r, p = stats.spearmanr(df[feat_col], df[target_col])
        ax.set_title(f"{feat_title}\n({label})", fontsize=10, fontweight="bold")
        ax.set_xlabel(feat_title, fontsize=9)
        ax.set_ylabel("Hallucination Ratio", fontsize=9)
        ax.text(0.05, 0.92, f"Spearman rho = {r:.2f} ({fmt_p(p)})",
                transform=ax.transAxes, fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85, edgecolor="gray"))

fig.suptitle(f"Pooled across {n_langs} languages (N = {len(df)}); line = mean per decile bin, "
             "band = 95% CI; x-axis trimmed to 0.5-99.5 percentile", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "scatter_trends.png"), dpi=300)
plt.close()

# Zoomed trend-only view: both hallucination definitions, y-axis zoomed in
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
colors = {"Char_Ratio_Hard": "#b34700", "Ann_Proportion_Soft": "#2b5c8f"}
for ax, (feat_col, feat_title) in zip(axes, core_plot_features):
    for label, target_col in targets.items():
        t = binned_trend(df[feat_col], df[target_col])
        ax.fill_between(t["x"], t["lo"], t["hi"], color=colors[label], alpha=0.2)
        ax.plot(t["x"], t["y"], color=colors[label], linewidth=2.5, marker="o", ms=4, label=label)
    lo, hi = df[feat_col].quantile([0.005, 0.995])
    ax.set_xlim(lo, hi)
    ax.set_xlabel(feat_title, fontsize=10)
    ax.set_ylabel("Mean hallucination ratio", fontsize=10)
    ax.set_title(feat_title, fontsize=10, fontweight="bold")
axes[0].legend(fontsize=8)
fig.suptitle("Binned mean trend (deciles, 95% CI), y-axis zoomed in", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "trend_zoomed.png"), dpi=300)
plt.close()

# ======================================================================
# 3. KDE by popularity tier (tiers defined on Views 30d tertiles)
# ======================================================================
print("Generating KDE plots...")
tier_order = ["Tail (Low Pop)", "Torso (Mid Pop)", "Head (High Pop)"]
df["pop_tier"] = pd.qcut(df["log_views"], q=3, labels=tier_order)
palette = dict(zip(tier_order, ["#d95f02", "#7570b3", "#1b9e77"]))  # clearly distinct

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (label, target_col) in zip(axes, targets.items()):
    sns.kdeplot(
        data=df, x=target_col, hue="pop_tier", hue_order=tier_order,
        common_norm=False, fill=True, alpha=0.12, palette=palette,
        linewidth=2.2, clip=(0, 1), cut=0, ax=ax,
    )
    leg = ax.get_legend()
    if leg is not None:
        leg.set_title("Popularity tier (Views 30d)")
    ymax = ax.get_ylim()[1]
    for i, tier in enumerate(tier_order):
        m = df.loc[df["pop_tier"] == tier, target_col].mean()
        ax.axvline(m, color=palette[tier], linestyle="--", linewidth=1.5)
        # stagger label heights so they never overlap
        ax.text(m + 0.01, ymax * (0.60 - 0.09 * i), f"mean {m:.2f}", color=palette[tier],
                ha="left", va="center", fontsize=8.5, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
    ax.set_title(f"Hallucination Ratio by Popularity ({label})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Hallucination Ratio", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_xlim(0, 1)

fig.text(0.5, -0.01, "KDE truncated to [0, 1]; dashed lines = tier means.",
         ha="center", fontsize=8.5, style="italic")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "kde_by_popularity.png"), dpi=300, bbox_inches="tight")
plt.close()

print("Done: heatmap_*.png, scatter_trends.png, trend_zoomed.png, kde_by_popularity.png")