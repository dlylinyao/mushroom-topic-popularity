import re
import numpy as np
import pandas as pd

# 1. Load the existing validation and test sets
val_df = pd.read_csv("data/val_all_with_pop.csv")
test_df = pd.read_csv("data/test_all_with_pop.csv")
val_df['split'] = 'val'
test_df['split'] = 'test'
df = pd.concat([val_df, test_df], ignore_index=True)

# 2. Derive the hallucination ratio from existing columns (main dependent variable)
def parse_hard_labels(hl_str):
    if pd.isna(hl_str) or str(hl_str).strip() in ['[]', '']:
        return []
    matches = re.findall(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]', str(hl_str))
    return [(int(m[0]), int(m[1])) for m in matches]

hallu_ratios = []
for _, row in df.iterrows():
    spans = parse_hard_labels(row['hard_labels'])
    char_set = set()
    for s, e in spans:
        char_set.update(range(s, e))
    t_len = len(str(row['model_output_text']))
    hallu_ratios.append(len(char_set) / t_len if t_len > 0 else 0.0)

df['hallu_ratio'] = hallu_ratios

# 3. Log-transform features (main predictors and controls)
df['log_views'] = np.log1p(df['views_30d'])
df['log_edits'] = np.log1p(df['edits_30d'])
df['log_page_size'] = np.log1p(df['page_size'])
df['log_len'] = np.log1p(df['model_output_text'].apply(lambda x: len(str(x))))

# 4. Save as a unified analysis table
df.to_csv("full_analysis_dataset.csv", index=False)
print("Analysis table generated. Total samples:", len(df))