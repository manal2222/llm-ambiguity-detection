# Shared loading, metric, and test functions for the analysis scripts.
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUTPUT = os.path.join(ROOT, "analysis", "output")
SEED = 42

MODELS = {"Claude": "Claude Sonnet 5", "GPT": "GPT-5.4 nano", "LLaMA": "Llama-3-8B-Instruct",
          "Qwen": "Qwen3-8B", "Phi": "Phi-4-mini-instruct"}
STRATEGIES = ["ZeroShot", "FewShot", "CoT", "SelfRefine", "RichContext"]
DATASETS = ["CA", "PAA", "ReqEval", "DAMIR", "QuRE"]
N_TEST = {"CA": 152, "PAA": 186, "ReqEval": 70, "DAMIR": 22, "QuRE": 199}


def load(model, strategy, dataset):
    """Return id, gold_label, predicted_class for one model, strategy, and dataset, sorted by id."""
    path = os.path.join(RESULTS, strategy, f"results_{model}-{strategy}-test.xlsx")
    df = pd.read_excel(path, sheet_name=f"{dataset}-test", dtype=str)
    df = df[["id", "gold_label", "predicted_class"]].copy()
    df["gold_label"] = df["gold_label"].str.strip().str.capitalize()
    df["predicted_class"] = df["predicted_class"].fillna("").str.strip().str.capitalize()
    df = df.sort_values("id", key=lambda s: s.astype(int)).reset_index(drop=True)
    assert len(df) == N_TEST[dataset] and df["id"].is_unique, (model, strategy, dataset)
    return df


_CACHE = {}


def preds(model, strategy, dataset):
    """Cached (gold, pred) arrays; pred is True for Ambiguous. Any other output counts as Unambiguous."""
    key = (model, strategy, dataset)
    if key not in _CACHE:
        df = load(model, strategy, dataset)
        _CACHE[key] = (df["gold_label"].eq("Ambiguous").to_numpy(), df["predicted_class"].eq("Ambiguous").to_numpy(),
                       df["id"].to_numpy())
    return _CACHE[key]


def macro_f1(gold, pred):
    """Macro-F1 (x100) over the two classes. gold, pred: boolean arrays (True = Ambiguous),
    or 2-D arrays with one prediction vector per row (returns one score per row)."""
    gold = np.asarray(gold, bool)
    pred = np.asarray(pred, bool)
    scores = 0.0
    for g, p in ((gold, pred), (~gold, ~pred)):
        tp = (g & p).sum(-1)
        fp = (~g & p).sum(-1)
        fn = (g & ~p).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        scores = scores + f1
    return 100 * scores / 2


def permutation_test(gold, pred_a, pred_b, n=100_000, seed=SEED):
    """Two-sided paired permutation test on the difference in Macro-F1 (a - b).
    In each permutation, the two predictions are swapped for each requirement with probability 0.5."""
    gold, a, b = (np.asarray(x, bool) for x in (gold, pred_a, pred_b))
    observed = macro_f1(gold, a) - macro_f1(gold, b)
    rng = np.random.default_rng(seed)
    count, done, chunk = 0, 0, 10_000
    while done < n:
        k = min(chunk, n - done)
        swap = rng.random((k, len(gold))) < 0.5
        pa, pb = np.where(swap, b, a), np.where(swap, a, b)
        diff = macro_f1(gold, pa) - macro_f1(gold, pb)
        count += int((np.abs(diff) >= abs(observed) - 1e-12).sum())
        done += k
    return observed, (count + 1) / (n + 1)


def bootstrap_indices(n_resamples=10_000, seed=SEED):
    """Bootstrap resamples of the test requirements, one index matrix per dataset (in DATASETS order).
    The same resamples are used for every configuration on a dataset."""
    rng = np.random.default_rng(seed)
    return {d: rng.integers(0, N_TEST[d], size=(n_resamples, N_TEST[d])) for d in DATASETS}


def bootstrap_ci(gold, pred, idx):
    """95% percentile bootstrap confidence interval of Macro-F1, given resample indices."""
    gold, pred = np.asarray(gold, bool), np.asarray(pred, bool)
    scores = macro_f1(gold[idx], pred[idx])
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)


def holm(pvalues):
    """Holm-adjusted p-values."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def majority(pred_matrix):
    """Majority vote of five members; pred_matrix: members x items boolean (True = Ambiguous)."""
    return np.asarray(pred_matrix).sum(0) >= 3
