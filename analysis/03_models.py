"""
Statistical (in-sample) models of hallucination on Wikipedia metadata, revised
after supervisor feedback on 07_modeling:

  - language x model_id interaction: every (language, model) combination gets its
    own intercept ("cell" fixed effect). Most models appear in only one language
    (38 models, 47 non-empty cells), so lang + model + lang:model collapses to
    exactly these 47 cell dummies.
  - no cross-validation: the goal is statistical explanation, not prediction, so
    we report in-sample fit (R2 / adj. R2 / AIC / BIC) and nested-model tests.
  - third outcome (annotator proportion) modelled as binomial counts:
    n_marked "successes" out of n_annotators (non-None annotators).

Additional changes compared to 07_modeling:
  - output length (log characters) as a control: it correlates with the
    character-level ratios (rho ~0.3) and with views.
  - edits_30d is 0 for ~80% of pages, so it enters as a binary "any edit" flag.
  - collinearity: besides the joint model and one-feature-at-a-time models, a single
    "prominence" score (first principal component of the five log features).
  - mixed model (random intercepts for language and model-within-language) as a
    sensitivity check for the two continuous outcomes.

Steps
  0. Data and predictors
  1. Nested model sequence (block-wise contribution of each set of predictors)
  2. Metadata coefficients (joint, one-at-a-time, prominence score)
  3. Mixed-model sensitivity check
  4. Tables (csv) and figures (png) into ./model_outputs_v2

Requires: pandas numpy matplotlib statsmodels
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")

DATA_PATH = ROOT / "data" / "full_analysis_dataset.csv"
OUT_DIR = ROOT / "results" / "models"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Data and variables: language x model cells, output length; PC1 prominence score
# 0. Data and predictors
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

cont_map = {
    "log_page_length": "Page length",
    "log_views": "Views (30d)",
    "log_inlinks": "Inlinks",
    "log_outlinks": "Outlinks",
    "log_extlinks": "Extlinks",
}
# z-score: coefficient = effect of a 1 standard-deviation increase of the log feature
for c in cont_map:
    df["z_" + c] = (df[c] - df[c].mean()) / df[c].std()
df["z_len"] = (df["log_len"] - df["log_len"].mean()) / df["log_len"].std()
df["has_edit"] = (df["edits_30d"] > 0).astype(float)

meta_terms = ["z_" + c for c in cont_map] + ["has_edit"]
term_label = {**{"z_" + c: n for c, n in cont_map.items()},
              "has_edit": "Any edit (30d)", "prominence": "Prominence (PC1)"}

# prominence = first principal component of the five standardized log features
Z = df[["z_" + c for c in cont_map]].values
eigval, eigvec = np.linalg.eigh(np.cov(Z, rowvar=False))
pc1 = eigvec[:, -1] * np.sign(eigvec[:, -1].sum())     # orient: higher = more prominent
df["prominence"] = Z @ pc1
df["prominence"] = (df["prominence"] - df["prominence"].mean()) / df["prominence"].std()
pc1_share = eigval[-1] / eigval.sum()
pd.Series(pc1, index=list(cont_map.values()), name="PC1_loading").round(3).to_csv(
    os.path.join(OUT_DIR, "prominence_loadings.csv"))
print(f"Prominence (PC1) explains {pc1_share:.1%} of the variance of the five log features")
print(pd.Series(pc1, index=list(cont_map.values())).round(2).to_string())

# language x model interaction = one intercept per (language, model) cell
df["cell"] = df["lang"] + " | " + df["model_id"]
cell_n = df["cell"].value_counts()
print(f"\n{df['model_id'].nunique()} models, {df['cell'].nunique()} language x model cells "
      f"(smallest: {cell_n.min()} rows; cells with < 5 rows: {(cell_n < 5).sum()})")

# third outcome as counts
df["n_unmarked"] = df["n_annotators"] - df["n_marked"]

lang_term = "C(lang, Treatment(reference='EN'))"
blocks = [
    ("Language", f"{lang_term}"),
    ("+ Model", f"{lang_term} + C(model_id)"),
    ("+ Language x Model", "C(cell)"),
    ("+ Output length", "C(cell) + z_len"),
    ("+ Metadata", "C(cell) + z_len + " + " + ".join(meta_terms)),
]
full_rhs = blocks[-1][1]
base_rhs = blocks[-2][1]

ols_targets = {"Char_Ratio_Hard": "hallu_ratio", "Char_Ratio_Soft": "hallu_ratio_soft"}
binom_target = ("Annotator_Prop", "n_marked + n_unmarked")

# Cells where every annotator flagged every item carry no information once the cell
# has its own intercept (and make the binomial intercept go to infinity).
cell_has_var = df.groupby("cell")["n_unmarked"].transform("sum") > 0
df_bin = df[cell_has_var].copy()
print(f"Binomial model: {len(df_bin)} rows in {df_bin['cell'].nunique()} cells "
      f"({len(df) - len(df_bin)} rows dropped from cells where everyone always flagged)")

# ----------------------------------------------------------------------
# Nested models: add blocks one by one, R^2 gain + F / LR tests -> nested_model_fit.csv
# 1. Nested model sequence
# ----------------------------------------------------------------------
fit_rows = []
for tname, tcol in ols_targets.items():
    prev = None
    for bname, rhs in blocks:
        m = smf.ols(f"{tcol} ~ {rhs}", data=df).fit()
        row = {"target": tname, "block": bname, "n": int(m.nobs), "df_model": int(m.df_model),
               "R2": m.rsquared, "adj_R2": m.rsquared_adj, "AIC": m.aic, "BIC": m.bic}
        if prev is not None:
            f, p, ddf = m.compare_f_test(prev)
            row.update({"delta_R2": m.rsquared - prev.rsquared, "test_stat": f,
                        "test_df": int(ddf), "test_p": p, "test": "F"})
        fit_rows.append(row)
        prev = m

bname_t, bcounts = binom_target
prev = None
for bname, rhs in blocks:
    m = smf.glm(f"{bcounts} ~ {rhs}", data=df_bin, family=sm.families.Binomial()).fit()
    pseudo = 1 - m.llf / m.llnull                         # McFadden pseudo-R2
    row = {"target": bname_t, "block": bname, "n": int(m.nobs), "df_model": int(m.df_model),
           "R2": pseudo, "adj_R2": np.nan, "AIC": m.aic, "BIC": m.bic_llf}
    if prev is not None:
        lr = 2 * (m.llf - prev.llf)                       # likelihood-ratio test
        ddf = int(m.df_model - prev.df_model)
        row.update({"delta_R2": pseudo - (1 - prev.llf / prev.llnull), "test_stat": lr,
                    "test_df": ddf, "test_p": stats.chi2.sf(lr, ddf), "test": "LR chi2"})
    fit_rows.append(row)
    prev = m

fit_df = pd.DataFrame(fit_rows)
fit_df.round(4).to_csv(os.path.join(OUT_DIR, "nested_model_fit.csv"), index=False)
print("\n=== Nested models (in-sample; R2 = McFadden pseudo-R2 for Annotator_Prop) ===")
print(fit_df[["target", "block", "df_model", "R2", "adj_R2", "delta_R2", "AIC",
              "test", "test_stat", "test_df", "test_p"]].round(4).to_string(index=False))

# ----------------------------------------------------------------------
# Effect of each feature: alone / joint / PC1 -> metadata_coefficients.csv
# 2. Metadata coefficients
# ----------------------------------------------------------------------
def ame_pp(model, data, term):
    """Average change in predicted probability (pp) for +1 SD (or 0 -> 1 for has_edit)."""
    lo, hi = data.copy(), data.copy()
    if term == "has_edit":
        lo[term], hi[term] = 0.0, 1.0
    else:
        hi[term] = hi[term] + 1
    return 100 * float(np.mean(model.predict(hi) - model.predict(lo)))


def coef_rows(spec, terms, rhs):
    out = []
    for tname, tcol in ols_targets.items():
        m = smf.ols(f"{tcol} ~ {rhs}", data=df).fit(cov_type="HC1")
        ci = m.conf_int()
        for t in terms:
            out.append({"spec": spec, "target": tname, "term": term_label[t],
                        "effect_pp": 100 * m.params[t], "CI_low": 100 * ci.loc[t, 0],
                        "CI_high": 100 * ci.loc[t, 1], "p": m.pvalues[t]})
    m = smf.glm(f"{bcounts} ~ {rhs}", data=df_bin, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df_bin["id"])[0]})
    ci = m.conf_int()
    for t in terms:
        # the CI of the average marginal effect is approximated by scaling the
        # log-odds CI with the ratio AME / coefficient
        ame = ame_pp(m, df_bin, t)
        scale = ame / m.params[t] if m.params[t] != 0 else 0.0
        out.append({"spec": spec, "target": bname_t, "term": term_label[t],
                    "effect_pp": ame, "CI_low": scale * ci.loc[t, 0],
                    "CI_high": scale * ci.loc[t, 1], "p": m.pvalues[t],
                    "odds_ratio": np.exp(m.params[t])})
    return out


rows = coef_rows("Joint (all metadata)", meta_terms, full_rhs)
for t in meta_terms:
    rows += coef_rows("One at a time", [t], f"{base_rhs} + {t}")
rows += coef_rows("Prominence score", ["prominence"], f"{base_rhs} + prominence")
coef_df = pd.DataFrame(rows)
coef_df.round(4).to_csv(os.path.join(OUT_DIR, "metadata_coefficients.csv"), index=False)

print("\n=== Metadata effects, controlling for language x model cells and output length ===")
print("effect_pp: percentage points per +1 SD (Any edit: 0 -> 1).")
print("Char ratios: OLS, HC1 robust SE. Annotator_Prop: binomial GLM, average marginal "
      "effect, SE clustered by item.")
for spec in coef_df["spec"].unique():
    print(f"\n--- {spec} ---")
    sub = coef_df[coef_df.spec == spec].pivot(index="term", columns="target", values="effect_pp")
    pv = coef_df[coef_df.spec == spec].pivot(index="term", columns="target", values="p")
    print(sub.round(2).astype(str).add(pv.map(lambda p: " ***" if p < .001 else " **" if p < .01
                                               else " *" if p < .05 else "")).to_string())

# ----------------------------------------------------------------------
# Mixed-model robustness check -> mixed_model_check.csv
# 3. Mixed-model sensitivity check (continuous outcomes)
#    random intercept per language + variance component for model within language
# ----------------------------------------------------------------------
mixed_rows = []
for tname, tcol in ols_targets.items():
    mm = smf.mixedlm(f"{tcol} ~ z_len + " + " + ".join(meta_terms), data=df,
                     groups=df["lang"], re_formula="1",
                     vc_formula={"model": "0 + C(model_id)"}).fit(reml=True)
    var_lang = float(mm.cov_re.iloc[0, 0])
    var_model = float(mm.vcomp[0])
    for t in meta_terms:
        mixed_rows.append({"target": tname, "term": term_label[t],
                           "effect_pp": 100 * mm.params[t], "p": mm.pvalues[t],
                           "var_language": var_lang, "var_model_in_language": var_model,
                           "var_residual": mm.scale})
mixed_df = pd.DataFrame(mixed_rows)
mixed_df.round(5).to_csv(os.path.join(OUT_DIR, "mixed_model_check.csv"), index=False)
print("\n=== Mixed model check (random: language, model within language) ===")
print(mixed_df.pivot(index="term", columns="target", values="effect_pp").round(2).to_string())
print(mixed_df.groupby("target")[["var_language", "var_model_in_language", "var_residual"]]
      .first().round(4).to_string())

# ----------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------
target_names = list(ols_targets) + [bname_t]
colors = {"Char_Ratio_Hard": "#b34700", "Char_Ratio_Soft": "#2b5c8f", "Annotator_Prop": "#1b9e77"}

# Figure: R^2 gain per block -> r2_by_block.png
# 4a. Block-wise contribution to (pseudo-)R2
fig, ax = plt.subplots(figsize=(9, 4.4))
block_names = [b for b, _ in blocks]
block_colors = ["#cccccc", "#9ecae1", "#4292c6", "#fdae6b", "#e6550d"]
for i, tname in enumerate(target_names):
    sub = fit_df[fit_df.target == tname].set_index("block").loc[block_names]
    inc = sub["R2"].diff().fillna(sub["R2"].iloc[0]).values
    left = 0
    for j, (b, v) in enumerate(zip(block_names, inc)):
        ax.barh(i, v, left=left, color=block_colors[j], edgecolor="white",
                label=b if i == 0 else None)
        left += v
    ax.text(left + 0.004, i, f"{left:.3f}", va="center", fontsize=9)
ax.set_yticks(range(len(target_names)))
ax.set_yticklabels([f"{t}\n(pseudo-R$^2$)" if t == bname_t else t for t in target_names])
ax.invert_yaxis()
ax.set_xlabel("In-sample R$^2$ added by each block (sequential)")
ax.set_title("What explains hallucination? Block-wise contribution", fontsize=10, fontweight="bold")
ax.set_xlim(0, fit_df["R2"].max() * 1.12)
ax.legend(ncol=3, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "r2_by_block.png"), dpi=300)
plt.close(fig)

# Figure: forest plot -> metadata_effects.png
# 4b. Forest plot of metadata effects: joint vs one-at-a-time, plus prominence
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
order = [term_label[t] for t in meta_terms] + [term_label["prominence"]]
for ax, tname in zip(axes, target_names):
    for k, (spec, marker, dy) in enumerate([("Joint (all metadata)", "o", -0.15),
                                            ("One at a time", "s", 0.15),
                                            ("Prominence score", "D", 0.0)]):
        sub = coef_df[(coef_df.target == tname) & (coef_df.spec == spec)].set_index("term")
        sub = sub.reindex([o for o in order if o in sub.index])
        y = np.array([order.index(t) for t in sub.index]) + dy
        ax.errorbar(sub["effect_pp"], y,
                    xerr=[sub["effect_pp"] - sub["CI_low"], sub["CI_high"] - sub["effect_pp"]],
                    fmt=marker, ms=5, capsize=2.5, color=colors[tname],
                    alpha=1.0 if k != 1 else 0.55, label=spec)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("Change in hallucination (pp) per +1 SD\n(Any edit: 0 -> 1)")
    ax.set_title(f"{tname}\n(controls: language x model, output length; 95% CI)",
                 fontsize=10, fontweight="bold")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT_DIR, "metadata_effects.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nDone. Tables and figures saved in ./{OUT_DIR}/")
