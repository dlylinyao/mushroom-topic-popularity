import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")  # set once before creating figures

DATA_PATH = ROOT / "data" / "full_analysis_dataset.csv"
OUT_DIR = ROOT / "results" / "descriptive"
os.makedirs(OUT_DIR, exist_ok=True)
if not os.path.exists(DATA_PATH):
  raise FileNotFoundError(f"{DATA_PATH} not found")

df = pd.read_csv(DATA_PATH)

feature_map = {
    "log_page_length": "Page Length (bytes)",
    "log_views": "Views (30d)",
    "log_inlinks": "Inlinks (Total)",
    "log_outlinks": "Outlinks (Wikilinks)",
    "log_extlinks": "Extlinks (Citations)",
    "log_edits": "Edits (30d)",
}
features = {k: v for k, v in feature_map.items() if k in df.columns}
feature_names = list(features.values())

# The three hallucination measures (only columns that exist)
all_targets = {
    "Char_Ratio_Hard": "hallu_ratio",
    "Ann_Proportion_Soft": "hallu_ratio_soft",
    "Annotator_Trigger_Prop": "hallu_annotator_prop",
}
targets = {k: v for k, v in all_targets.items() if v in df.columns}

# ======================================================================
# Pooled correlations for the three measures -> global_correlations_3metrics.csv
# 0. Global correlation table
# ======================================================================
print("\n" + "=" * 90)
print("GLOBAL SPEARMAN CORRELATIONS (POOLED ACROSS ALL LANGUAGES)")
print("=" * 90)

table_rows = []
for col, feat_name in features.items():
  row_dict = {"Metadata Feature": feat_name}
  for label, target_col in targets.items():
    valid = df[[col, target_col]].dropna()
    r, p = stats.spearmanr(valid[col], valid[target_col])
    row_dict[f"{target_col} (rho)"] = f"{r:.3f}"
    row_dict[f"{target_col} (p-value)"] = f"{p:.2e}"
  table_rows.append(row_dict)

corr_table_df = pd.DataFrame(table_rows)
print(corr_table_df.to_string(index=False))
corr_table_df.to_csv(
    os.path.join(OUT_DIR, "global_correlations_3metrics.csv"), index=False
)
print("=" * 90 + "\n--> Saved table to: global_correlations_3metrics.csv\n")

# ======================================================================
# Per-language heatmaps (cells significant after Bonferroni) -> heatmap_*.png
# 1. Heatmaps: centered colour bar (-0.5, 0.5) + Bonferroni-masked cells
# ======================================================================
print("Generating heatmaps...")
n_langs = df["lang"].nunique()
n_tests = n_langs * len(features)  # 14 x 6 = 84
alpha_corr = 0.05 / n_tests

for label, target_col in targets.items():
  corr_rows, pval_rows = {}, {}
  for lang, grp in df.groupby("lang"):
    corr_rows[lang], pval_rows[lang] = {}, {}
    for col, name in features.items():
      valid = grp[[col, target_col]].dropna()
      if valid[col].nunique() > 1 and valid[target_col].nunique() > 1:
        r, p = stats.spearmanr(valid[col], valid[target_col])
      else:
        r, p = np.nan, 1.0
      corr_rows[lang][name], pval_rows[lang][name] = r, p

  corr_df = pd.DataFrame(corr_rows).T[feature_names]
  pval_df = pd.DataFrame(pval_rows).T[feature_names]

  # sort by mean correlation (most negative language first)
  order = corr_df.mean(axis=1).sort_values().index
  corr_df, pval_df = corr_df.loc[order], pval_df.loc[order]

  mask = (pval_df >= alpha_corr) | corr_df.isna()  # mask non-significant cells
  n_sig = int((~mask).sum().sum())

  fig, ax = plt.subplots(figsize=(10, 8))
  # light grey background
  sns.heatmap(
      np.zeros(corr_df.shape),
      cmap=sns.color_palette(["#f0f0f0"]),
      cbar=False,
      linewidths=0.5,
      linecolor="white",
      ax=ax,
      xticklabels=False,
      yticklabels=False,
  )
  sns.heatmap(
      corr_df,
      mask=mask,
      annot=True,
      fmt=".2f",
      annot_kws={"fontsize": 8},
      cmap="vlag",
      vmin=-0.5,
      vmax=0.5,
      center=0.0,
      linewidths=0.5,
      linecolor="white",
      cbar_kws={"label": f"Spearman's rho with {target_col}"},
      ax=ax,
  )
  ax.set_title(
      f"Cross-Lingual Sensitivity: Metadata vs. {target_col}\n"
      f"Only cells with p < 0.05/{n_tests} = {alpha_corr:.1e} shown "
      f"(Bonferroni, {n_sig}/{n_tests} significant)",
      fontsize=11,
      fontweight="bold",
      pad=12,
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
#    Four core features: Page Length, Views, Inlinks, Extlinks
# ======================================================================
print("Generating 4-feature scatter plots...")
core_plot_features = [
    ("log_page_length", "Page Length (log bytes)"),
    ("log_views", "Views (log 30d)"),
    ("log_inlinks", "Inlinks (log count)"),
    ("log_extlinks", "Extlinks (log count)"),
]


def fmt_p(p):
  return "p < 1e-300" if p == 0 else f"p = {p:.1e}"


def binned_trend(x, y, q=10):
  """Mean of y and 95% CI (1.96 * SEM) within each decile bin."""
  valid = pd.DataFrame({"x": x, "y": y}).dropna()
  bins = pd.qcut(valid["x"], q=q, duplicates="drop")
  g = valid.groupby(bins, observed=True)
  out = g.agg(x=("x", "median"), y=("y", "mean"), sem=("y", "sem"))
  out["lo"], out["hi"] = (
      out["y"] - 1.96 * out["sem"],
      out["y"] + 1.96 * out["sem"],
  )
  return out


n_targets = len(targets)
n_feats = len(core_plot_features)

# Scatter + decile trends -> scatter_trends.png
# (1) 3 x 4 grid: all points with binned mean trend
fig, axes = plt.subplots(
    n_targets, n_feats, figsize=(19, 3.8 * n_targets), sharey=True
)
if n_targets == 1:
  axes = np.array([axes])

for row_idx, (label, target_col) in enumerate(targets.items()):
  for col_idx, (feat_col, feat_title) in enumerate(core_plot_features):
    ax = axes[row_idx, col_idx]
    valid = df[[feat_col, target_col]].dropna()
    ax.scatter(
        valid[feat_col], valid[target_col], alpha=0.12, s=8, color="#4a6fa5"
    )
    t = binned_trend(valid[feat_col], valid[target_col])
    ax.fill_between(t["x"], t["lo"], t["hi"], color="#d95f02", alpha=0.25)
    ax.plot(t["x"], t["y"], color="#b34700", linewidth=2.8, marker="o", ms=5)

    lo, hi = valid[feat_col].quantile([0.005, 0.995])
    ax.set_xlim(lo - 0.2, hi + 0.2)
    ax.set_ylim(-0.02, 1.02)

    r, p = stats.spearmanr(valid[feat_col], valid[target_col])
    ax.set_title(f"{feat_title}\n({label})", fontsize=10, fontweight="bold")
    ax.set_xlabel(feat_title, fontsize=9)
    ax.set_ylabel("Hallucination Metric", fontsize=9)
    # If values sit near the top (e.g. Annotator_Trigger_Prop), put the label bottom-left so it does not hide the line
    text_y = 0.04 if valid[target_col].mean() > 0.5 else 0.92
    ax.text(
        0.05,
        text_y,
        f"Spearman rho = {r:.2f} ({fmt_p(p)})",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            alpha=0.85,
            edgecolor="gray",
        ),
    )

fig.suptitle(
    f"Pooled across {n_langs} languages (N = {len(df)}); line = mean per"
    " decile bin, band = 95% CI; x-axis trimmed to 0.5-99.5 percentile",
    fontsize=11,
    y=1.01,
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUT_DIR, "scatter_trends.png"), dpi=300, bbox_inches="tight"
)
plt.close()

# Zoomed trends -> trend_zoomed.png
# (2) 1 x 4 grid: trend lines only
fig, axes = plt.subplots(1, n_feats, figsize=(19, 4.4), sharey=True)
colors = {
    "Char_Ratio_Hard": "#b34700",
    "Ann_Proportion_Soft": "#2b5c8f",
    "Annotator_Trigger_Prop": "#1b9e77",
}
for ax, (feat_col, feat_title) in zip(axes, core_plot_features):
  for label, target_col in targets.items():
    t = binned_trend(df[feat_col], df[target_col])
    c = colors.get(label, "#333333")
    ax.fill_between(t["x"], t["lo"], t["hi"], color=c, alpha=0.18)
    ax.plot(t["x"], t["y"], color=c, linewidth=2.4, marker="o", ms=4, label=label)
  lo, hi = df[feat_col].quantile([0.005, 0.995])
  ax.set_xlim(lo, hi)
  ax.set_xlabel(feat_title, fontsize=10)
  ax.set_ylabel("Mean hallucination metric", fontsize=10)
  ax.set_title(feat_title, fontsize=10, fontweight="bold")

axes[0].legend(fontsize=8.5, loc="lower left")
fig.suptitle(
    "Binned mean trend (deciles, 95% CI), y-axis zoomed in", fontsize=11, y=1.02
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUT_DIR, "trend_zoomed.png"), dpi=300, bbox_inches="tight"
)
plt.close()

# ======================================================================
# 3. KDE by popularity tier
# ======================================================================
print("Generating KDE plots...")
tier_order = ["Tail (Low Pop)", "Torso (Mid Pop)", "Head (High Pop)"]
df["pop_tier"] = pd.qcut(df["log_views"], q=3, labels=tier_order)
palette = dict(zip(tier_order, ["#d95f02", "#7570b3", "#1b9e77"]))

fig, axes = plt.subplots(1, n_targets, figsize=(6.2 * n_targets, 4.8))
if n_targets == 1:
  axes = np.array([axes])

for idx, (label, target_col) in enumerate(targets.items()):
  ax = axes[idx]
  sns.kdeplot(
      data=df,
      x=target_col,
      hue="pop_tier",
      hue_order=tier_order,
      common_norm=False,
      fill=True,
      alpha=0.15,
      palette=palette,
      linewidth=2.2,
      clip=(0, 1),
      cut=0,
      ax=ax,
      legend=(idx == 0),  # legend only in the first panel
  )

  if idx == 0 and ax.get_legend() is not None:
    ax.get_legend().set_title("Popularity tier (Views 30d)")

  ymax = ax.get_ylim()[1]
  for i, tier in enumerate(tier_order):
    m = df.loc[df["pop_tier"] == tier, target_col].mean()
    ax.axvline(m, color=palette[tier], linestyle="--", linewidth=1.5)

    # place the label left of the line if the mean is > 0.65, so it stays inside the axes
    if m > 0.65:
      x_text, ha_pos = m - 0.015, "right"
    else:
      x_text, ha_pos = m + 0.015, "left"

    ax.text(
        x_text,
        ymax * (0.80 - 0.09 * i),
        f"mean {m:.2f}",
        color=palette[tier],
        ha=ha_pos,
        va="center",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5),
    )

  ax.set_title(
      f"Hallucination Metric by Popularity\n({label})",
      fontsize=10,
      fontweight="bold",
  )
  ax.set_xlabel("Hallucination Metric", fontsize=10)
  ax.set_ylabel("Density", fontsize=10)
  ax.set_xlim(-0.02, 1.02)

fig.text(
    0.5,
    -0.01,
    "KDE truncated to [0, 1]; dashed lines = tier means.",
    ha="center",
    fontsize=8.5,
    style="italic",
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUT_DIR, "kde_by_popularity.png"), dpi=300, bbox_inches="tight"
)
plt.close()

# ======================================================================
# 4. Seaborn PairGrid: joint distribution of the features
# ======================================================================
print("Generating PairGrid for metadata features...")
pair_features = [
    "log_page_length",
    "log_views",
    "log_inlinks",
    "log_extlinks",
    "log_outlinks",
    "log_edits",
]
pair_cols = [c for c in pair_features if c in df.columns]
rename_dict = {
    "log_page_length": "Page Length",
    "log_views": "Views (30d)",
    "log_inlinks": "Inlinks",
    "log_extlinks": "Extlinks",
    "log_outlinks": "Outlinks",
    "log_edits": "Edits (30d)",
}
# Drop pages with failed metadata (page_length_bytes == 0, e.g. tst-en-65); they distort the lowess line
pair_src = df[df["page_length_bytes"] > 0] if "page_length_bytes" in df.columns else df
n_dropped = len(df) - len(pair_src)
langs = pair_src["lang"]
pair_df = pair_src[pair_cols].rename(columns=rename_dict)
pair_names = list(pair_df.columns)

# Within-language percentile ranks remove between-language differences (e.g. median views EU 5 vs FA 2707)
within_rank = pair_df.groupby(langs).rank(pct=True)
within_centered = within_rank - within_rank.groupby(langs).transform("mean")
rho_pooled = pair_df.corr(method="spearman")
rho_within = within_centered.corr()  # within-language Spearman (pooled within-language ranks)


def annotate_upper(g, lines_fn):
  """Upper triangle: write the correlation coefficients."""
  for i, j in zip(*np.triu_indices_from(g.axes, 1)):
    ax = g.axes[i, j]
    ax.annotate(
        lines_fn(pair_names[j], pair_names[i]),
        xy=(0.5, 0.5),
        xycoords=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="none"),
    )
    ax.set_axis_off()


# Feature joint distribution coloured by language (pooled vs within) -> metadata_pairgrid.png
# (1) Log features coloured by language; upper triangle shows pooled and within-language rho
lang_order = sorted(langs.unique())
lang_palette = dict(zip(lang_order, sns.color_palette("tab20", len(lang_order))))
g = sns.PairGrid(
    pair_df.assign(Language=langs.values),
    vars=pair_names,
    hue="Language",
    hue_order=lang_order,
    palette=lang_palette,
    diag_sharey=False,
    height=1.9,
)
g.map_lower(sns.scatterplot, s=6, alpha=0.35, linewidth=0)
g.map_diag(sns.kdeplot, common_norm=False, linewidth=0.9, warn_singular=False)
annotate_upper(
    g,
    lambda a, b: f"pooled {rho_pooled.loc[a, b]:.2f}\nwithin {rho_within.loc[a, b]:.2f}",
)
g.add_legend(title="Language", markerscale=3)
g.fig.subplots_adjust(top=0.95)
g.fig.suptitle(
    "Joint Distributions of Wikipedia Metadata Features (log scale, coloured by language)\n"
    f"upper: Spearman rho pooled vs. within-language; N = {len(pair_df)}"
    f" ({n_dropped} page with 0 bytes removed)",
    fontsize=12,
    fontweight="bold",
)
plt.savefig(
    os.path.join(OUT_DIR, "metadata_pairgrid.png"), dpi=300, bbox_inches="tight"
)
plt.close()

# Joint distribution of within-language ranks -> metadata_pairgrid_within_lang.png
# (2) Within-language percentile ranks only
g = sns.PairGrid(within_rank, diag_sharey=False, height=1.9)
g.map_lower(
    sns.regplot,
    scatter_kws={"alpha": 0.08, "s": 5, "color": "#4a6fa5"},
    line_kws={"color": "#d95f02", "linewidth": 1.5},
    lowess=True,
)
g.map_diag(sns.histplot, color="#4a6fa5", bins=20)
annotate_upper(g, lambda a, b: f"rho = {rho_within.loc[a, b]:.2f}")
g.fig.subplots_adjust(top=0.95)
g.fig.suptitle(
    "Within-language Joint Distributions (percentile rank within each language)\n"
    "Edits: ~80% of pages have 0 edits in 30 days, hence the tied block at low ranks",
    fontsize=12,
    fontweight="bold",
)
plt.savefig(
    os.path.join(OUT_DIR, "metadata_pairgrid_within_lang.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print(
    "\nDone. Generated:"
    "\n - global_correlations_3metrics.csv"
    "\n - heatmap_*.png (3 files)"
    "\n - scatter_trends.png (3 x 4 grid)"
    "\n - trend_zoomed.png (1 x 4 grid)"
    "\n - kde_by_popularity.png (1 x 3 densities)"
    "\n - metadata_pairgrid.png (feature joint distribution, coloured by language)"
    "\n - metadata_pairgrid_within_lang.png (joint distribution of within-language ranks)"
)