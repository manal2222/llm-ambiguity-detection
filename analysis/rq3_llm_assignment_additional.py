# Additional analysis (not reported in the paper): distribution of the categories assigned by the
# LLM to the 349 analyzed requirements, a generalization check on the test set (chi-squared test
# with a permutation p-value, 10,000 permutations), and LLM-author agreement on the 18 requirements.
# Usage: python3 rq3_llm_assignment_additional.py
#   (reads qualitative/additional_llm_assignment/, writes analysis/output/)
import os
import numpy as np
import pandas as pd
from common import ROOT, OUTPUT, DATASETS, SEED

os.makedirs(OUTPUT, exist_ok=True)
A = os.path.join(ROOT, "qualitative", "additional_llm_assignment")
a = pd.read_csv(os.path.join(A, "rq3_llm_assignment.csv"))

table = pd.crosstab([a.primary_category, a.error_type], a.dataset).reindex(columns=DATASETS, fill_value=0)
table["Total"] = table.sum(axis=1)
table.to_csv(os.path.join(OUTPUT, "additional_rq3_llm_category_counts.csv"))
print(table.to_string(), "\n")
print("Other:", int((a.primary_category == "Other").sum()))
for e in ("FN", "FP"):
    s = a[a.error_type == e].primary_category.value_counts()
    print(e, int(s.sum()), {k: f"{v} ({100 * v / s.sum():.0f}%)" for k, v in s.items()})


def chi2(labels, groups):
    t = pd.crosstab(labels, groups).to_numpy().astype(float)
    exp = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return ((t - exp) ** 2 / exp).sum(), (t.shape[0] - 1) * (t.shape[1] - 1)


labels, groups = a.primary_category.to_numpy(), (a.split == "test").to_numpy()
stat, dof = chi2(labels, groups)
rng = np.random.default_rng(SEED)
perm = [chi2(labels, rng.permutation(groups))[0] for _ in range(10_000)]
p = (1 + sum(x >= stat - 1e-12 for x in perm)) / (1 + len(perm))
print(f"\ntest set: {int(groups.sum())} requirements; chi2({dof}) = {stat:.2f}, permutation p = {p:.2f}")

v = pd.read_csv(os.path.join(A, "rq3_llm_vs_authors_18.csv"))
print(f"LLM agreed with the authors' resolved category on {int((v.llm_primary == v.resolved_primary).sum())} of {len(v)}")
