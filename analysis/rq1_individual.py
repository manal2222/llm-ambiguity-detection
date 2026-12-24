# RQ1: Macro-F1 of the 125 individual configurations (5 LLMs x 5 strategies x 5 datasets),
# 95% bootstrap confidence intervals, and paired permutation tests (Holm-corrected) for
#   (a) each pair of LLMs under ZeroShot (50 comparisons), and
#   (b) each other strategy against ZeroShot for the same LLM (100 comparisons).
# Usage: python3 rq1_individual.py   (reads results/, writes analysis/output/)
import os
from itertools import combinations
import numpy as np
import pandas as pd
from common import (MODELS, STRATEGIES, DATASETS, OUTPUT, preds, macro_f1, permutation_test,
                    bootstrap_indices, bootstrap_ci, holm)

os.makedirs(OUTPUT, exist_ok=True)

# Scores and confidence intervals
boot = bootstrap_indices()
rows = []
for m in MODELS:
    for s in STRATEGIES:
        for d in DATASETS:
            gold, pred, _ = preds(m, s, d)
            lo, hi = bootstrap_ci(gold, pred, boot[d])
            rows.append({"llm": MODELS[m], "strategy": s, "dataset": d, "macro_f1": macro_f1(gold, pred),
                         "ci_low": lo, "ci_high": hi, "ci_width": hi - lo})
scores = pd.DataFrame(rows)
scores.round(1).to_csv(os.path.join(OUTPUT, "rq1_macro_f1.csv"), index=False)

# (a) LLM pairs under ZeroShot
tests_a = []
for d in DATASETS:
    for m1, m2 in combinations(MODELS, 2):
        gold, p1, _ = preds(m1, "ZeroShot", d)
        _, p2, _ = preds(m2, "ZeroShot", d)
        diff, p = permutation_test(gold, p1, p2)
        tests_a.append({"dataset": d, "llm_a": MODELS[m1], "llm_b": MODELS[m2], "diff": diff, "p": p})
tests_a = pd.DataFrame(tests_a)
tests_a["p_holm"] = holm(tests_a["p"].tolist())
tests_a.to_csv(os.path.join(OUTPUT, "rq1_tests_llm_pairs_zeroshot.csv"), index=False)

# (b) Strategies against ZeroShot
tests_b = []
for m in MODELS:
    for s in STRATEGIES[1:]:
        for d in DATASETS:
            gold, ps, _ = preds(m, s, d)
            _, pz, _ = preds(m, "ZeroShot", d)
            diff, p = permutation_test(gold, ps, pz)
            tests_b.append({"llm": MODELS[m], "strategy": s, "dataset": d, "diff": diff, "p": p})
tests_b = pd.DataFrame(tests_b)
tests_b["p_holm"] = holm(tests_b["p"].tolist())
tests_b.to_csv(os.path.join(OUTPUT, "rq1_tests_strategies_vs_zeroshot.csv"), index=False)

# Summary
f1 = scores.round({"macro_f1": 1})
print("Macro-F1 (%)")
print(f1.pivot_table(index=["llm", "strategy"], columns="dataset", values="macro_f1")[DATASETS]
      .reindex(pd.MultiIndex.from_product([MODELS.values(), STRATEGIES])).to_string(), "\n")
lo, hi = f1.loc[f1.macro_f1.idxmin()], f1.loc[f1.macro_f1.idxmax()]
print(f"range: {lo.macro_f1} ({lo.llm}, {lo.strategy}, {lo.dataset}) to {hi.macro_f1} ({hi.llm}, {hi.strategy}, {hi.dataset})")
for d in DATASETS:
    sub = f1[f1.dataset == d]
    best = sub.groupby("llm").macro_f1.max().sort_values(ascending=False)
    b = sub.loc[sub.macro_f1.idxmax()]
    print(f"{d}: best {b.llm} {b.strategy} {b.macro_f1}; second LLM {best.index[1]} {best.iloc[1]}; "
          f"gap {best.iloc[0] - best.iloc[1]:.1f}; range {sub.macro_f1.min()}-{sub.macro_f1.max()}")

b = tests_b.copy()
b["diff1"] = [round(x, 1) for x in
              f1.set_index(["llm", "strategy", "dataset"]).loc[list(zip(b.llm, b.strategy, b.dataset)), "macro_f1"].to_numpy()
              - f1.set_index(["llm", "strategy", "dataset"]).loc[list(zip(b.llm, ["ZeroShot"] * len(b), b.dataset)), "macro_f1"].to_numpy()]
print(f"\nstrategies vs ZeroShot: improved {(b.diff1 > 0).sum()} of 100, decreased {(b.diff1 < 0).sum()}, tied {(b.diff1 == 0).sum()}")
print("improvements per dataset:", b[b.diff1 > 0].groupby("dataset").size().to_dict())
print("largest gain per dataset:", b.groupby("dataset").diff1.max().to_dict())

sig = tests_a[tests_a.p_holm < 0.05]
print(f"\n(a) LLM pairs under ZeroShot significant: {len(sig)} of 50, max adjusted p = {sig.p_holm.max():.3f}")
print(sig.round(3).to_string(index=False))
sig = tests_b[tests_b.p_holm < 0.05]
print(f"\n(b) strategies vs ZeroShot significant: {len(sig)} of 100, max adjusted p = {sig.p_holm.max():.3f}")
print(sig.round(3).to_string(index=False))
print("\nmedian bootstrap CI width per dataset:",
      scores.assign(w=scores.ci_width.round(1)).groupby("dataset").w.median()[DATASETS].to_dict())
