import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import re
import ast
import json
import numpy as np
import pandas as pd

# ==========================================
# 1. Load the validation and test CSV files and merge them
# ==========================================
val_path = ROOT / "data" / "val_all_with_pop.csv"
test_path = ROOT / "data" / "test_all_with_pop.csv"

print(f"--> Reading: {val_path} and {test_path} ...")
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

val_df['split'] = 'val'
test_df['split'] = 'test'
df = pd.concat([val_df, test_df], ignore_index=True)
print(f"--> Merged. Total items: {len(df)} (validation: {len(val_df)}, test: {len(test_df)})\n")

# ==========================================
# 2. Outcome variables: three hallucination measures
# ==========================================
# (1) Majority-vote hard labels (character-based hard ratio)
def parse_hard_labels(hl_str):
    if pd.isna(hl_str) or str(hl_str).strip() in ['[]', '']:
        return []
    matches = re.findall(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]', str(hl_str))
    return [(int(m[0]), int(m[1])) for m in matches]

# Hard ratio: characters marked by the majority of annotators / all characters
def calc_hard_hallu_ratio(row):
    spans = parse_hard_labels(row['hard_labels'])
    char_set = set()
    for s, e in spans:
        char_set.update(range(s, e))
    t_len = len(str(row['model_output_text']))
    return len(char_set) / t_len if t_len > 0 else 0.0

# (2) Soft labels (annotator-weighted character ratio)
def parse_soft_labels(sl_str):
    if pd.isna(sl_str) or str(sl_str).strip() in ['[]', '']:
        return []
    pattern = r"\{'start':\s*(\d+),\s*'prob':\s*([\d\.]+),\s*'end':\s*(\d+)\}"
    matches = re.findall(pattern, str(sl_str))
    return [{'start': int(m[0]), 'prob': float(m[1]), 'end': int(m[2])} for m in matches]

# Soft ratio: sum(span length x share of annotators) / all characters
def calc_soft_hallu_ratio(row):
    spans = parse_soft_labels(row['soft_labels'])
    t_len = len(str(row['model_output_text']))
    if t_len == 0:
        return 0.0
    weighted_chars = sum((s['end'] - s['start']) * s['prob'] for s in spans)
    return weighted_chars / t_len

# (3) Proportion of annotators who marked anything
#       - contains [int, int] -> marked a valid span         (counts in denominator and numerator)
#       - empty list []       -> saw the item, marked nothing (counts in denominator only)
#       - None                -> placeholder, not assigned    (not counted)
#     Evidence: EN lists 95 entries per item (~11 real annotators), ZH 53 (~6), AR/CA/DE/FI test 4 (exactly 1 None);
#     the official soft_labels probabilities are always k/(number of non-None entries), never k/95 or k/4.
#     The old definition (None counted in the denominator) is kept as hallu_annotator_prop_all_entries for comparison.
# Annotator proportion: [] counts in the denominator, None does not (see above)
def count_annotators(row):
    ann_val = row.get('annotations', None)
    empty = pd.Series({'n_entries': 0, 'n_annotators': 0, 'n_marked': 0})
    if pd.isna(ann_val):
        return empty

    ann_str = str(ann_val).strip()
    # Split into one block per annotator_id (single or double quotes)
    blocks = re.split(r"['\"]annotator_id['\"]\s*:", ann_str)[1:]
    if not blocks:
        return empty

    # Denominator: annotators whose labels are not None (including [])
    n_valid = sum(1 for b in blocks if not re.search(r"['\"]labels['\"]\s*:\s*None", b))
    # Numerator: annotators whose block contains a span [int, int]
    n_marked = sum(1 for b in blocks if re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", b))
    return pd.Series({'n_entries': len(blocks), 'n_annotators': n_valid, 'n_marked': n_marked})

print("--> Computing the three hallucination measures...")
df['hallu_ratio'] = df.apply(calc_hard_hallu_ratio, axis=1)             # measure 1: hard ratio
df['hallu_ratio_soft'] = df.apply(calc_soft_hallu_ratio, axis=1)        # measure 2: soft ratio
df[['n_entries', 'n_annotators', 'n_marked']] = df.apply(count_annotators, axis=1)   # measure 3: numerator / denominator
df['hallu_annotator_prop'] = np.where(df['n_annotators'] > 0,
                                      df['n_marked'] / df['n_annotators'].replace(0, np.nan),
                                      np.nan)                           # measure 3: annotator proportion
df['hallu_annotator_prop_all_entries'] = df['n_marked'] / df['n_entries'].replace(0, np.nan)  # old definition (None in denominator)

# ==========================================
# 3. Log-transform all features (long-tailed distributions)
# ==========================================
print("--> Log-transforming metadata features...")
df['log_len'] = np.log1p(df['model_output_text'].apply(lambda x: len(str(x))))
df['log_views'] = np.log1p(df['views_30d'])
df['log_edits'] = np.log1p(df['edits_30d'])

len_col = 'page_length_bytes' if 'page_length_bytes' in df.columns else 'page_size'
df['log_page_length'] = np.log1p(df[len_col])

if 'inlinks_all' in df.columns:
    df['log_inlinks'] = np.log1p(df['inlinks_all'])
if 'outlinks_count' in df.columns:
    df['log_outlinks'] = np.log1p(df['outlinks_count'])
if 'extlinks_count' in df.columns:
    df['log_extlinks'] = np.log1p(df['extlinks_count'])

# ==========================================
# 4. Save the analysis table and print sanity checks
# ==========================================
output_file = ROOT / "data" / "full_analysis_dataset.csv"
df.to_csv(output_file, index=False)
print(f"\n--> Done. Analysis table saved to: {output_file}")

# Sanity-check statistics
check_cols = [c for c in [
    'log_views', 'log_inlinks', 'log_outlinks', 'log_page_length', 'log_edits',
    'hallu_ratio', 'hallu_ratio_soft', 'hallu_annotator_prop'
] if c in df.columns]
print("\nDescriptive statistics of core features and the three measures:")
print(df[check_cols].describe().round(3))

# Checks for the annotator proportion
print("\nAnnotator proportion checks:")
print("Distribution of annotators per item:", df['n_annotators'].value_counts().sort_index().to_dict())
print("Per language: entries / actual annotators (median):")
print(df.groupby('lang')[['n_entries', 'n_annotators']].median().astype(int).T.to_string())
print("Per-language mean (new vs old definition):")
print(df.groupby('lang')[['hallu_annotator_prop', 'hallu_annotator_prop_all_entries']].mean().round(3).T.to_string())
print(f"mean = {df['hallu_annotator_prop'].mean():.3f}; "
      f"share marked by all annotators = {(df['hallu_annotator_prop'] == 1).mean():.1%}; "
      f"missing = {df['hallu_annotator_prop'].isna().sum()}")
if 'id' in df.columns:
    print("val-ar-21 (expected n_annotators=3, n_marked=2, prop=0.667):")
    print(df.loc[df['id'] == 'val-ar-21', ['id', 'n_annotators', 'n_marked', 'hallu_annotator_prop']].to_string(index=False))