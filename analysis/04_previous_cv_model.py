# Previous model (5-fold cross-validation by page), the 'Previous' column of the comparison table
"""
Simple statistical models: predict hallucination ratio from Wikipedia metadata.

Steps
  0. Load data, z-score the (already log-transformed) metadata features
  1. Collinearity check (VIF)
  2. Models fitted on all data (for interpretation)
       - OLS (+ robust SE)                 : effect in "percentage points per 1 SD"
       - Fractional logit (GLM, binomial)  : respects the [0, 1] target
       - Mixed model (random intercept per language)
  3. Grouped 5-fold cross-validation (grouped by Wikipedia URL) to measure
     how well metadata predicts hallucination on UNSEEN pages
  4. Save tables (csv) and figures (png) into ./model_outputs

Requires: pandas numpy matplotlib statsmodels scikit-learn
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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

DATA_PATH = ROOT / "data" / "full_analysis_dataset.csv"
OUT_DIR = ROOT / "results" / "models_cv_previous"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 0. Data
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

feature_map = {
    "log_page_length": "Page length",
    "log_views": "Views (30d)",
    "log_inlinks": "Inlinks",
    "log_outlinks": "Outlinks",
    "log_extlinks": "Extlinks",
    "log_edits": "Edits (30d)",
}
feats = [c for c in feature_map if c in df.columns]
targets = {"Char_Ratio_Hard": "hallu_ratio", "Ann_Proportion_Soft": "hallu_ratio_soft"}

# z-score: coefficient = effect of a 1 standard-deviation increase of the log feature
for c in feats:
    df["z_" + c] = (df[c] - df[c].mean()) / df[c].std()
zfeats = ["z_" + c for c in feats]

groups = df["wikipedia_url"].values          # same page never in train and test
lang_dummies = pd.get_dummies(df["lang"], prefix="lang", drop_first=True).astype(float)
model_dummies = pd.get_dummies(df["model_id"], prefix="mdl", drop_first=True).astype(float)

# ----------------------------------------------------------------------
# 1. Collinearity (VIF): > 5 is a warning sign, > 10 is a problem
# ----------------------------------------------------------------------
def vif_table(X):
    out = {}
    for c in X.columns:
        others = sm.add_constant(X.drop(columns=c))
        r2 = sm.OLS(X[c], others).fit().rsquared
        out[c] = 1 / (1 - r2)
    return pd.Series(out, name="VIF")

vif = vif_table(df[zfeats])
vif.index = [feature_map[c[2:]] for c in vif.index]
vif.round(2).to_csv(os.path.join(OUT_DIR, "vif.csv"))
print("\n=== VIF (collinearity among metadata features) ===")
print(vif.round(2).to_string())

# ----------------------------------------------------------------------
# 2. Full-data models (for interpretation)
# ----------------------------------------------------------------------
lang_term = "C(lang, Treatment(reference='EN'))" if "EN" in set(df["lang"]) else "C(lang)"
formula_rhs = " + ".join(zfeats) + " + " + lang_term

coef_rows, mixed_rows = [], []
fits = {}
for tname, tcol in targets.items():
    # (a) OLS with heteroskedasticity-robust SE
    ols = smf.ols(f"{tcol} ~ {formula_rhs}", data=df).fit(cov_type="HC1")
    # (b) fractional logit: binomial GLM on a [0,1] outcome, robust SE
    glm = smf.glm(f"{tcol} ~ {formula_rhs}", data=df,
                  family=sm.families.Binomial()).fit(cov_type="HC1")
    # (c) mixed model: random intercept per language, metadata effects shared
    mixed = smf.mixedlm(f"{tcol} ~ " + " + ".join(zfeats), data=df,
                        groups=df["lang"]).fit(reml=True)
    fits[tname] = (ols, glm, mixed)

    for z in zfeats:
        ci = ols.conf_int().loc[z]
        gci = glm.conf_int().loc[z]
        coef_rows.append({
            "target": tname, "feature": feature_map[z[2:]],
            "OLS_pp_per_SD": ols.params[z] * 100,
            "OLS_CI_low": ci[0] * 100, "OLS_CI_high": ci[1] * 100,
            "OLS_p": ols.pvalues[z],
            "Logit_coef": glm.params[z],
            "Logit_CI_low": gci[0], "Logit_CI_high": gci[1],
            "Logit_p": glm.pvalues[z],
            "Mixed_pp_per_SD": mixed.params[z] * 100,
            "Mixed_p": mixed.pvalues[z],
        })
    var_re = float(mixed.cov_re.iloc[0, 0])
    mixed_rows.append({"target": tname, "language_variance": var_re,
                       "residual_variance": mixed.scale,
                       "ICC_language": var_re / (var_re + mixed.scale)})
    print(f"\n=== {tname}: OLS (metadata + language fixed effects) ===")
    print(f"R2 = {ols.rsquared:.3f}, adj R2 = {ols.rsquared_adj:.3f}, N = {int(ols.nobs)}")

coef_df = pd.DataFrame(coef_rows)
coef_df.round(4).to_csv(os.path.join(OUT_DIR, "coefficients.csv"), index=False)
mixed_df = pd.DataFrame(mixed_rows)
mixed_df.round(4).to_csv(os.path.join(OUT_DIR, "mixed_model_variance.csv"), index=False)

print("\n=== Effect of +1 SD in each feature (percentage points of hallucination ratio, OLS) ===")
print(coef_df[["target", "feature", "OLS_pp_per_SD", "OLS_CI_low", "OLS_CI_high", "OLS_p"]]
      .round(3).to_string(index=False))
print("\n=== Share of variance due to language (mixed model ICC) ===")
print(mixed_df.round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 3. Grouped cross-validation: how well do we predict unseen pages?
# ----------------------------------------------------------------------
specs = {
    "Language only": lambda: lang_dummies,
    "Metadata only": lambda: df[zfeats],
    "Metadata + language": lambda: pd.concat([df[zfeats], lang_dummies], axis=1),
    "Metadata + language + model_id": lambda: pd.concat([df[zfeats], lang_dummies, model_dummies], axis=1),
}


def fit_predict(kind, Xtr, ytr, Xte):
    Xtr, Xte = sm.add_constant(Xtr, has_constant="add"), sm.add_constant(Xte, has_constant="add")
    if kind == "OLS":
        return sm.OLS(ytr, Xtr).fit().predict(Xte)
    res = sm.GLM(ytr, Xtr, family=sm.families.Binomial()).fit()
    return res.predict(Xte)


gkf = GroupKFold(n_splits=5)
cv_rows, cv_preds = [], {}
for tname, tcol in targets.items():
    y = df[tcol].values
    for sname, make_X in specs.items():
        X = make_X()
        for kind in ["OLS", "Fractional logit"]:
            pred = np.zeros(len(df))
            fold_r2 = []
            for tr, te in gkf.split(X, y, groups):
                p = np.asarray(fit_predict(kind, X.iloc[tr], y[tr], X.iloc[te]))
                pred[te] = p
                fold_r2.append(r2_score(y[te], p))
            cv_rows.append({"target": tname, "model": kind, "predictors": sname,
                            "CV_R2": r2_score(y, pred),
                            "CV_R2_fold_sd": np.std(fold_r2),
                            "CV_MAE": np.mean(np.abs(y - pred))})
            cv_preds[(tname, kind, sname)] = pred

cv_df = pd.DataFrame(cv_rows)
cv_df.round(4).to_csv(os.path.join(OUT_DIR, "cv_results.csv"), index=False)
print("\n=== Cross-validated performance (5-fold, grouped by page URL) ===")
print(cv_df.round(3).to_string(index=False))

print("\n=== Extra predictive value of metadata on top of language (delta CV R2, OLS) ===")
for tname in targets:
    sub = cv_df[(cv_df.target == tname) & (cv_df.model == "OLS")].set_index("predictors")["CV_R2"]
    print(f"{tname}: {sub['Metadata + language'] - sub['Language only']:+.3f} "
          f"(language only {sub['Language only']:.3f} -> +metadata {sub['Metadata + language']:.3f})")

# ----------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------
# 4a. Effect sizes (forest plot)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
# same feature order in both panels (sorted by effect under the first target)
feat_order = (coef_df[coef_df.target == list(targets)[0]]
              .sort_values("OLS_pp_per_SD")["feature"].tolist())
for ax, (tname, _) in zip(axes, targets.items()):
    sub = coef_df[coef_df.target == tname].set_index("feature").loc[feat_order].reset_index()
    ypos = np.arange(len(sub))
    ax.errorbar(sub["OLS_pp_per_SD"], ypos,
                xerr=[sub["OLS_pp_per_SD"] - sub["OLS_CI_low"],
                      sub["OLS_CI_high"] - sub["OLS_pp_per_SD"]],
                fmt="o", color="#b34700", ecolor="#b34700", capsize=3)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_yticks(ypos)
    ax.set_yticklabels(sub["feature"])
    ax.set_xlabel("Change in hallucination ratio (percentage points) per +1 SD")
    ax.set_title(f"{tname}\n(OLS, adjusted for language, 95% CI)", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "effect_sizes.png"), dpi=300)
plt.close(fig)

# 4b. Cross-validated R2 by predictor set
fig, ax = plt.subplots(figsize=(9, 4.2))
plot_df = cv_df[cv_df.model == "OLS"]
order = list(specs.keys())
width = 0.38
for i, (tname, color) in enumerate(zip(targets, ["#b34700", "#2b5c8f"])):
    vals = [plot_df[(plot_df.target == tname) & (plot_df.predictors == s)]["CV_R2"].iloc[0] for s in order]
    ax.bar(np.arange(len(order)) + (i - 0.5) * width, vals, width, label=tname, color=color)
ax.set_xticks(np.arange(len(order)))
ax.set_xticklabels(order, rotation=15, ha="right")
ax.set_ylabel("Cross-validated R$^2$ (unseen pages)")
ax.set_title("How much of the variation in hallucination can we predict?", fontsize=10, fontweight="bold")
ax.set_ylim(0, 0.21)
ax.legend(ncol=2, loc="upper left")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "cv_r2.png"), dpi=300)
plt.close(fig)

# 4c. Predicted vs observed (binned) for the Metadata + language OLS model
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, sharex=True)
for ax, (tname, tcol) in zip(axes, targets.items()):
    pred = cv_preds[(tname, "OLS", "Metadata + language")]
    d = pd.DataFrame({"pred": pred, "obs": df[tcol].values})
    d["bin"] = pd.qcut(d["pred"], 10, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(pred=("pred", "mean"), obs=("obs", "mean"))
    ax.plot([0.1, 0.6], [0.1, 0.6], "--", color="gray", label="perfect")
    ax.plot(g["pred"], g["obs"], "o-", color="#2b5c8f", label="decile means")
    ax.set_xlabel("Predicted (cross-validated)")
    ax.set_ylabel("Observed mean")
    ax.set_title(f"{tname}: calibration", fontsize=10, fontweight="bold")
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "calibration.png"), dpi=300)
plt.close(fig)

print(f"\nDone. Tables and figures saved in ./{OUT_DIR}/")