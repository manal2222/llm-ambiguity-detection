# RQ3 (quantitative): Figures 3 and 4 of the paper.
# Fig. 3: error overlap (Jaccard index) between prompting strategies, per dataset; an error is an
#         LLM-requirement pair, pooled over the five LLMs.
# Fig. 4: error overlap (Jaccard index) between LLMs, per dataset; an error is a strategy-requirement
#         pair, pooled over the five strategies.
# Each panel ends with a bar: share of ensemble errors where all five members were wrong (red) or a
# correct minority was outvoted (yellow), for the prompt-level (Fig. 3) and model-level (Fig. 4) ensembles.
# Usage: python3 rq3_overlap_figures.py   (reads results/, writes analysis/output/)
import os
from itertools import combinations
import numpy as np
import pandas as pd
from common import MODELS, STRATEGIES, DATASETS, OUTPUT, preds, majority

os.makedirs(OUTPUT, exist_ok=True)
S_ABBR = {"ZeroShot": "ZS", "FewShot": "FS", "CoT": "CoT", "SelfRefine": "SR", "RichContext": "RC"}
M_ABBR = {"Claude": "Cl", "GPT": "GPT", "LLaMA": "Ll", "Qwen": "Qw", "Phi": "Phi"}
M = list(MODELS)

gold, wrong, pred = {}, {}, {}
for d in DATASETS:
    for m in M:
        for s in STRATEGIES:
            g, p, _ = preds(m, s, d)
            gold[d] = g
            pred[m, s, d] = p
            wrong[m, s, d] = p != g


def jaccard(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else np.nan


def overlap(d, kind):
    """Pairwise Jaccard indices within dataset d: between strategies (kind='strategies') or LLMs."""
    if kind == "strategies":
        items, err = STRATEGIES, lambda x: np.concatenate([wrong[m, x, d] for m in M])
    else:
        items, err = M, lambda x: np.concatenate([wrong[x, s, d] for s in STRATEGIES])
    return {(a, b): jaccard(err(a), err(b)) for a, b in combinations(items, 2)}


def ensemble_share(d, kind):
    """(ensemble errors with all members wrong, all ensemble errors) within dataset d."""
    all_wrong = errors = 0
    if kind == "strategies":  # prompt-level ensembles: one per LLM
        for m in M:
            e = majority([pred[m, s, d] for s in STRATEGIES]) != gold[d]
            all_wrong += int((e & np.all([wrong[m, s, d] for s in STRATEGIES], 0)).sum())
            errors += int(e.sum())
    else:  # model-level ensembles: one per strategy
        for s in STRATEGIES:
            e = majority([pred[m, s, d] for m in M]) != gold[d]
            all_wrong += int((e & np.all([wrong[m, s, d] for m in M], 0)).sum())
            errors += int(e.sum())
    return all_wrong, errors


def panel(d, kind):
    items, abbr, label = ((STRATEGIES, S_ABBR, "PL ens.") if kind == "strategies"
                          else (M, M_ABBR, "ML ens."))
    J = overlap(d, kind)
    t = ("\\begin{tabular}{@{}lcccc@{}}\n"
         f"\\multicolumn{{5}}{{c}}{{\\textbf{{{d}}}}} \\\\\n"
         " & " + " & ".join(abbr[x] for x in items[:4]) + " \\\\\n")
    for i in range(1, 5):
        cells = []
        for j in range(4):
            if j < i:
                v = round(J[items[j], items[i]], 2)  # shading follows the printed (rounded) value
                cells.append(f"\\cellcolor{{blue!{round((v - 0.2) * 85)}}}{('%.2f' % v)[1:]}")
            else:
                cells.append("")
        t += abbr[items[i]] + " & " + " & ".join(cells) + " \\\\\n"
    aw, er = ensemble_share(d, kind)
    share = aw / er
    a = round(share * 100)
    w1 = share * 2.2
    w2 = 2.2 - w1
    t += (f"\\textit{{{label}}} & \\multicolumn{{4}}{{@{{}}c@{{}}}}{{\\rule{{0pt}}{{2.8ex}}"
          f"\\rlap{{\\textcolor{{gray!60}}{{\\rule[2.45ex]{{2.2cm}}{{0.5pt}}}}}}"
          f"\\textcolor{{ensall}}{{\\rule{{{w1:.2f}cm}}{{1.9ex}}}}"
          f"\\llap{{\\makebox[{w1:.2f}cm]{{\\raisebox{{.35ex}}{{\\color{{white}}\\tiny\\textbf{{{a}\\%}}}}}}}}"
          f"\\textcolor{{ensout}}{{\\rule{{{w2:.2f}cm}}{{1.9ex}}}}"
          f"\\llap{{\\makebox[{w2:.2f}cm]{{\\raisebox{{.35ex}}{{\\tiny {100 - a}\\%}}}}}}}} \\\\\n"
          "\\end{tabular}")
    return t, J, (aw, er)


HEAD = ("\\definecolor{ensall}{HTML}{C2410C}\\definecolor{ensout}{HTML}{FBBF24}\n"
        "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\renewcommand{\\arraystretch}{1.2}\n")
rows = []
for kind, fname, note in [
        ("strategies", "fig-rq3-overlap-strategies.tex",
         "% Fig. 3: error overlap (Jaccard) between strategies per dataset, LLM--requirement pairs pooled over five LLMs\n"),
        ("LLMs", "fig-rq3-overlap-llms.tex",
         "% Fig. 4: error overlap (Jaccard) between LLMs per dataset, strategy--requirement pairs pooled over five strategies\n")]:
    parts = []
    for d in DATASETS:
        t, J, (aw, er) = panel(d, kind)
        parts.append(t)
        for (a, b), v in J.items():
            rows.append({"between": kind, "dataset": d, "a": MODELS.get(a, a), "b": MODELS.get(b, b), "jaccard": v})
        rows.append({"between": kind, "dataset": d, "a": "ensemble", "b": "all members wrong (%)",
                     "jaccard": 100 * aw / er})
    with open(os.path.join(OUTPUT, fname), "w") as f:
        f.write(note + HEAD + "\\hfill\n".join(parts) + "\n")
    print(f"wrote {fname}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUTPUT, "rq3_overlap_figures.csv"), index=False)
for kind in ["strategies", "LLMs"]:
    j = out[(out.between == kind) & (out.a != "ensemble")]
    e = out[(out.between == kind) & (out.a == "ensemble")].set_index("dataset").jaccard.round(0)
    print(f"\nJaccard between {kind}: {j.jaccard.min():.2f}-{j.jaccard.max():.2f}; "
          f"mean per dataset {j.groupby('dataset').jaccard.mean().round(2).loc[DATASETS].to_dict()}")
    print(f"ensemble errors with all members wrong (%): {e.loc[DATASETS].to_dict()}")
