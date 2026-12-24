# RQ3 (quantitative): misclassifications of every configuration and ensemble, SelfRefine label changes,
# common errors at three levels (same LLM across the five strategies; all five LLMs under the same
# strategy; all 25 configurations), pairwise error overlap (Jaccard index) between strategies and
# between LLMs, and the split of ensemble errors into "all members wrong" and "correct minority outvoted".
# It also writes the list of the 349 requirements analyzed qualitatively (common errors at levels i and ii).
# Figures 3 and 4 (Jaccard heat maps per dataset) are written by rq3_overlap_figures.py.
# Usage: python3 rq3_errors.py   (reads results/, writes analysis/output/)
import os
from itertools import combinations
import numpy as np
import pandas as pd
from common import MODELS, STRATEGIES, DATASETS, OUTPUT, RESULTS, preds, majority

os.makedirs(OUTPUT, exist_ok=True)
SHORT = {"Claude": "Claude", "GPT": "GPT", "LLaMA": "Llama", "Qwen": "Qwen", "Phi": "Phi"}

# wrong[m][s][d]: boolean array of misclassified requirements; gold[d]: True = Ambiguous
gold, ids, wrong, pred = {}, {}, {}, {}
for d in DATASETS:
    for m in MODELS:
        for s in STRATEGIES:
            g, p, i = preds(m, s, d)
            gold.setdefault(d, g)
            ids.setdefault(d, i)
            assert (gold[d] == g).all() and (ids[d] == i).all()
            pred[m, s, d] = p
            wrong[m, s, d] = p != g


def pl_ens(m, d):
    return majority([pred[m, s, d] for s in STRATEGIES])


def ml_ens(s, d):
    return majority([pred[m, s, d] for m in MODELS])


# 1. Error counts (Table: misclassifications across LLMs, strategies, and ensembles)
rows = []
for d in DATASETS:
    for s in STRATEGIES:
        r = {"dataset": d, "row": s}
        for m in MODELS:
            r[SHORT[m]] = int(wrong[m, s, d].sum())
        r["ML ens."] = int((ml_ens(s, d) != gold[d]).sum())
        r["Common"] = int(np.all([wrong[m, s, d] for m in MODELS], 0).sum())
        rows.append(r)
    r = {"dataset": d, "row": "PL ens."}
    for m in MODELS:
        r[SHORT[m]] = int((pl_ens(m, d) != gold[d]).sum())
    r["ML ens."] = np.nan
    r["Common"] = int(np.all([pl_ens(m, d) != gold[d] for m in MODELS], 0).sum())
    rows.append(r)
    r = {"dataset": d, "row": "Common"}
    for m in MODELS:
        r[SHORT[m]] = int(np.all([wrong[m, s, d] for s in STRATEGIES], 0).sum())
    r["ML ens."] = int(np.all([ml_ens(s, d) != gold[d] for s in STRATEGIES], 0).sum())
    r["Common"] = int(np.all([wrong[m, s, d] for m in MODELS for s in STRATEGIES], 0).sum())
    rows.append(r)
counts = pd.DataFrame(rows)
total = counts.groupby("row", sort=False).sum(numeric_only=True).reset_index().assign(dataset="Total")
total.loc[total.row == "PL ens.", "ML ens."] = np.nan
counts = pd.concat([counts, total], ignore_index=True)
counts.to_csv(os.path.join(OUTPUT, "rq3_error_counts.csv"), index=False)
t = counts[counts.dataset == "Total"].set_index("row")
indiv = t.loc[STRATEGIES, list(SHORT.values())]
print("Errors per configuration over the 629 test requirements:")
print(counts[counts.dataset == "Total"].to_string(index=False))
print(f"individual: {indiv.values.min()}-{indiv.values.max()}; prompt-level ensembles: "
      f"{int(t.loc['PL ens.', list(SHORT.values())].min())}-{int(t.loc['PL ens.', list(SHORT.values())].max())}; "
      f"model-level ensembles: {int(t.loc[STRATEGIES, 'ML ens.'].min())}-{int(t.loc[STRATEGIES, 'ML ens.'].max())}")

# 2. SelfRefine label changes
changed = to_correct = to_wrong = init_wrong = n = 0
for m in MODELS:
    path = os.path.join(RESULTS, "SelfRefine", f"results_{m}-SelfRefine-test.xlsx")
    for d in DATASETS:
        df = pd.read_excel(path, sheet_name=f"{d}-test", dtype=str)
        df = df.sort_values("id", key=lambda x: x.astype(int)).reset_index(drop=True)
        g = df["gold_label"].str.strip().str.capitalize().eq("Ambiguous").to_numpy()
        p0 = df["predicted_class_initial"].fillna("").str.strip().str.capitalize().eq("Ambiguous").to_numpy()
        p1 = df["predicted_class"].fillna("").str.strip().str.capitalize().eq("Ambiguous").to_numpy()
        n += len(g)
        changed += int((p0 != p1).sum())
        to_correct += int(((p0 != g) & (p1 == g)).sum())
        to_wrong += int(((p0 == g) & (p1 != g)).sum())
        init_wrong += int((p0 != g).sum())
print(f"\nSelfRefine: changed {changed} of {n} initial predictions ({100 * changed / n:.1f}%): "
      f"{to_correct} incorrect->correct, {to_wrong} correct->incorrect; initial errors {init_wrong}, "
      f"of which {init_wrong - to_correct} ({100 * (init_wrong - to_correct) / init_wrong:.0f}%) remained")

# 3. Common errors by level and error type (FN = ambiguous classified as unambiguous)
level_i, level_ii = {}, {}
for d in DATASETS:
    for m in MODELS:
        level_i[m, d] = np.all([wrong[m, s, d] for s in STRATEGIES], 0)
    for s in STRATEGIES:
        level_ii[s, d] = np.all([wrong[m, s, d] for m in MODELS], 0)
rows = []


def add(level, name, masks):
    r = {"level": level, "row": name}
    for d in DATASETS:
        r[f"{d}_FN"] = int((masks[d] & gold[d]).sum())
        r[f"{d}_FP"] = int((masks[d] & ~gold[d]).sum())
    r["FN"] = sum(r[f"{d}_FN"] for d in DATASETS)
    r["FP"] = sum(r[f"{d}_FP"] for d in DATASETS)
    r["All"] = r["FN"] + r["FP"]
    rows.append(r)


for m in MODELS:
    add("i", MODELS[m], {d: level_i[m, d] for d in DATASETS})
add("i", "Model-level ensemble", {d: np.all([ml_ens(s, d) != gold[d] for s in STRATEGIES], 0) for d in DATASETS})
for s in STRATEGIES:
    add("ii", s, {d: level_ii[s, d] for d in DATASETS})
add("ii", "Prompt-level ensemble", {d: np.all([pl_ens(m, d) != gold[d] for m in MODELS], 0) for d in DATASETS})
add("iii", "All 25 configurations", {d: np.all([wrong[m, s, d] for m in MODELS for s in STRATEGIES], 0)
                                     for d in DATASETS})
union_i = {d: np.any([level_i[m, d] for m in MODELS], 0) for d in DATASETS}
union_ii = {d: np.any([level_ii[s, d] for s in STRATEGIES], 0) for d in DATASETS}
analyzed = {d: union_i[d] | union_ii[d] for d in DATASETS}
add("analyzed", "Analyzed qualitatively", analyzed)
common = pd.DataFrame(rows)
common.to_csv(os.path.join(OUTPUT, "rq3_common_errors.csv"), index=False)
print("\nCommon errors by level and error type:")
print(common.to_string(index=False))
n_i = sum(int(union_i[d].sum()) for d in DATASETS)
n_ii = sum(int(union_ii[d].sum()) for d in DATASETS)
n_both = sum(int((union_i[d] & union_ii[d]).sum()) for d in DATASETS)
print(f"distinct requirements: level i {n_i}, level ii {n_ii}, both {n_both}, analyzed {n_i + n_ii - n_both}")

# List of the analyzed requirements (input of the qualitative analysis)
lst = []
for d in DATASETS:
    for k in np.where(analyzed[d])[0]:
        lst.append({"case_id": f"{d}-{int(ids[d][k]):04d}", "dataset": d, "id": int(ids[d][k]),
                    "reference_label": "Ambiguous" if gold[d][k] else "Unambiguous",
                    "error_type": "FN" if gold[d][k] else "FP",
                    "level_i_llms": ";".join(MODELS[m] for m in MODELS if level_i[m, d][k]),
                    "level_ii_strategies": ";".join(s for s in STRATEGIES if level_ii[s, d][k]),
                    "all_25_wrong": bool(np.all([wrong[m, s, d][k] for m in MODELS for s in STRATEGIES])),
                    "n_correct_of_25": int(sum(not wrong[m, s, d][k] for m in MODELS for s in STRATEGIES))})
pd.DataFrame(lst).to_csv(os.path.join(OUTPUT, "rq3_analyzed_requirements.csv"), index=False)


# 4. Error overlap (Jaccard index)
def jaccard(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else np.nan


rows = []
for d in DATASETS:  # strategies: LLM-requirement pairs of one dataset
    for s1, s2 in combinations(STRATEGIES, 2):
        a = np.concatenate([wrong[m, s1, d] for m in MODELS])
        b = np.concatenate([wrong[m, s2, d] for m in MODELS])
        rows.append({"between": "strategies", "within": d, "a": s1, "b": s2, "jaccard": jaccard(a, b)})
for d in DATASETS:  # LLMs: strategy-requirement pairs of one dataset
    for m1, m2 in combinations(MODELS, 2):
        a = np.concatenate([wrong[m1, s, d] for s in STRATEGIES])
        b = np.concatenate([wrong[m2, s, d] for s in STRATEGIES])
        rows.append({"between": "LLMs", "within": d, "a": MODELS[m1], "b": MODELS[m2], "jaccard": jaccard(a, b)})
jac = pd.DataFrame(rows)
jac.to_csv(os.path.join(OUTPUT, "rq3_jaccard.csv"), index=False)
print("\nJaccard between strategies, per dataset (min-max):")
print(jac[jac.between == "strategies"].groupby("within").jaccard.agg(["min", "max"]).round(2).loc[DATASETS].to_string())
print("overall:", jac[jac.between == "strategies"].jaccard.min().round(2), "-",
      jac[jac.between == "strategies"].jaccard.max().round(2))
print("Jaccard between LLMs, per dataset (min-max):")
print(jac[jac.between == "LLMs"].groupby("within").jaccard.agg(["min", "max"]).round(2).loc[DATASETS].to_string())
print("overall:", jac[jac.between == "LLMs"].jaccard.min().round(2), "-", jac[jac.between == "LLMs"].jaccard.max().round(2))

# 5. Ensemble errors: all members wrong vs. a correct minority outvoted
rows = []
for d in DATASETS:
    for m in MODELS:
        e = pl_ens(m, d) != gold[d]
        allw = np.all([wrong[m, s, d] for s in STRATEGIES], 0)
        rows.append({"level": "prompt", "group": MODELS[m], "dataset": d, "errors": int(e.sum()),
                     "all_wrong": int((e & allw).sum())})
    for s in STRATEGIES:
        e = ml_ens(s, d) != gold[d]
        allw = np.all([wrong[m, s, d] for m in MODELS], 0)
        rows.append({"level": "model", "group": s, "dataset": d, "errors": int(e.sum()),
                     "all_wrong": int((e & allw).sum())})
ens = pd.DataFrame(rows)
ens["outvoted"] = ens.errors - ens.all_wrong
ens.to_csv(os.path.join(OUTPUT, "rq3_ensemble_errors.csv"), index=False)
pl = ens[ens.level == "prompt"].groupby("dataset")[["errors", "all_wrong"]].sum().loc[DATASETS]
print("\nPrompt-level ensemble errors with all five strategies wrong, per dataset (%):")
print((100 * pl.all_wrong / pl.errors).round(0).to_dict())
ml = ens[ens.level == "model"].groupby("dataset")[["errors", "all_wrong"]].sum().loc[DATASETS]
print("Model-level ensemble errors with all five LLMs wrong, per dataset (%):")
print((100 * ml.all_wrong / ml.errors).round(0).to_dict())
