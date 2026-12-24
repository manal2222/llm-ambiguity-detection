# RQ3 (qualitative): agreement between the two authors on the 18 requirements that all 25
# configurations misclassified, and the distribution of their resolved categories (Table of the
# categories of the errors shared by all configurations).
# Usage: python3 rq3_categories.py   (reads qualitative/outputs/, writes analysis/output/)
import os
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from common import ROOT, OUTPUT

os.makedirs(OUTPUT, exist_ok=True)
Q = os.path.join(ROOT, "qualitative", "outputs")
h = pd.read_csv(os.path.join(Q, "rq3_human_validation.csv"))
cats = pd.read_csv(os.path.join(Q, "rq3_final_categories.csv"))

agree = int((h.author1_primary == h.author2_primary).sum())
kappa = cohen_kappa_score(h.author1_primary, h.author2_primary)
print(f"authors agreed on {agree} of {len(h)}; Cohen's kappa = {kappa:.2f}\n")

t = pd.crosstab(h.resolved_primary, h.error_type).reindex(index=cats["id"], columns=["FN", "FP"], fill_value=0)
t.insert(0, "Category", cats.set_index("id")["name"])
t["Total"] = t["FN"] + t["FP"]
t.loc["Total"] = ["", t["FN"].sum(), t["FP"].sum(), t["Total"].sum()]
t.index.name = "ID"
t.to_csv(os.path.join(OUTPUT, "rq3_category_counts.csv"))
print(t.to_string())
