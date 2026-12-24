# RQ2: majority-vote ensembles (an item is Ambiguous if at least three of the five members say so).
#   Prompt level: the five strategies of each LLM, per dataset (25 ensembles).
#   Model level: the five LLMs under each strategy, per dataset (25 ensembles).
# For each ensemble: Macro-F1, difference from ZeroShot (prompt level) and from the best member,
# paired permutation tests of the ensemble against each of its five members (125 comparisons per
# level, Holm), Fleiss' kappa among the members, and good and bad diversity (Brown and Kuncheva, 2010).
# Usage: python3 rq2_ensembles.py   (reads results/, writes analysis/output/)
import os
import numpy as np
import pandas as pd
from common import (MODELS, STRATEGIES, DATASETS, OUTPUT, preds, macro_f1, permutation_test, holm, majority)

os.makedirs(OUTPUT, exist_ok=True)
SHORT = {"ZeroShot": "ZS", "FewShot": "FS", "CoT": "CoT", "SelfRefine": "SR", "RichContext": "RC"}


def fleiss_kappa(votes, n_raters=5):
    """Fleiss' kappa for binary ratings; votes = number of raters choosing Ambiguous per item."""
    v = np.asarray(votes, dtype=float)
    counts = np.stack([v, n_raters - v], axis=1)
    p_j = counts.sum(0) / counts.sum()
    p_i = ((counts ** 2).sum(1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar, p_e = p_i.mean(), (p_j ** 2).sum()
    return (p_bar - p_e) / (1 - p_e)


def diversity(correct):
    """Good and bad diversity (x100) of a majority vote; correct = items x members boolean matrix."""
    m = correct.shape[1]
    frac_correct = correct.mean(1)
    ens_ok = correct.sum(1) > m / 2
    good = np.where(ens_ok, 1 - frac_correct, 0).mean() * 100
    bad = np.where(~ens_ok, frac_correct, 0).mean() * 100
    return good, bad


def analyse(level, groups):
    """groups: list of (group name, dataset, {member name: (model, strategy)})."""
    rows, tests = [], []
    for name, d, members in groups:
        gold = preds(*next(iter(members.values())), d)[0]
        P = np.array([preds(m, s, d)[1] for m, s in members.values()])
        for m, s in members.values():
            assert (preds(m, s, d)[0] == gold).all()
        ens = majority(P)
        f1 = {k: macro_f1(gold, P[i]) for i, k in enumerate(members)}
        ens_f1 = macro_f1(gold, ens)
        best = max(f1.values())
        correct = (P == gold).T
        good, bad = diversity(correct)
        rows.append({"level": level, "group": name, "dataset": d, "ensemble_f1": ens_f1,
                     "zeroshot_f1": f1.get("ZeroShot", np.nan), "best_member_f1": best,
                     "best_member": "/".join(k for k, v in f1.items() if round(v, 1) == round(best, 1)),
                     "worst_member_f1": min(f1.values()), "fleiss_kappa": fleiss_kappa(P.sum(0)),
                     "good_diversity": good, "bad_diversity": bad, "net_diversity": good - bad})
        for i, k in enumerate(members):
            diff, p = permutation_test(gold, ens, P[i])
            tests.append({"level": level, "group": name, "dataset": d, "member": k,
                          "ensemble_f1": ens_f1, "member_f1": f1[k], "diff": diff, "p": p})
    rows, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["p"].tolist())
    return rows, tests


prompt_groups = [(MODELS[m], d, {s: (m, s) for s in STRATEGIES}) for m in MODELS for d in DATASETS]
model_groups = [(s, d, {MODELS[m]: (m, s) for m in MODELS}) for s in STRATEGIES for d in DATASETS]
p_rows, p_tests = analyse("prompt", prompt_groups)
m_rows, m_tests = analyse("model", model_groups)
for df, name in ((p_rows, "rq2_prompt_level.csv"), (p_tests, "rq2_prompt_level_tests.csv"),
                 (m_rows, "rq2_model_level.csv"), (m_tests, "rq2_model_level_tests.csv")):
    df.to_csv(os.path.join(OUTPUT, name), index=False)

# Summary (differences use the scores rounded to one decimal, as reported)
r1 = lambda x: np.round(x, 1)
print("PROMPT LEVEL: ensemble Macro-F1, difference from ZeroShot, and from the best strategy")
p = p_rows.assign(ens=r1(p_rows.ensemble_f1), dzs=r1(r1(p_rows.ensemble_f1) - r1(p_rows.zeroshot_f1)),
                  dbest=r1(r1(p_rows.ensemble_f1) - r1(p_rows.best_member_f1)))
print(p[["group", "dataset", "ens", "dzs", "dbest", "best_member"]].to_string(index=False))
print(f"vs ZeroShot: better {(p.dzs > 0).sum()}, worse {(p.dzs < 0).sum()}, unchanged {(p.dzs == 0).sum()}")
print(f"vs best strategy: better {(p.dbest > 0).sum()}, worse {(p.dbest < 0).sum()}")
sig = p_tests[p_tests.p_holm < 0.05]
print(f"significant (125 comparisons): {len(sig)}")
print(sig[["group", "dataset", "member", "ensemble_f1", "member_f1", "p_holm"]].round(3).to_string(index=False))
print("ensemble vs ZeroShot significant:", int((p_tests[p_tests.member == "ZeroShot"].p_holm < 0.05).sum()))

print("\nMODEL LEVEL: ensemble Macro-F1 and difference from the best LLM")
m = m_rows.assign(ens=r1(m_rows.ensemble_f1), dbest=r1(r1(m_rows.ensemble_f1) - r1(m_rows.best_member_f1)))
print(m[["group", "dataset", "ens", "dbest", "best_member"]].to_string(index=False))
print(f"below the best LLM: {(m.dbest < 0).sum()} of 25")
sig = m_tests[m_tests.p_holm < 0.05]
print(f"significant (125 comparisons): {len(sig)}")
print(sig[["group", "dataset", "member", "ensemble_f1", "member_f1", "p_holm"]].round(3).to_string(index=False))

print("\nAGREEMENT AND DIVERSITY (Fleiss' kappa; net diversity in percentage points)")
for rows, name in ((p_rows, "prompt"), (m_rows, "model")):
    k = rows.pivot(index="group", columns="dataset", values="fleiss_kappa")[DATASETS].round(2)
    nd = rows.pivot(index="group", columns="dataset", values="net_diversity")[DATASETS].round(1)
    print(f"{name} level kappa\n{k}\n{name} level net diversity\n{nd}")
    print(f"median kappa = {rows.fleiss_kappa.median():.2f}; good > bad in {(rows.net_diversity > 0).sum()} of 25\n")
