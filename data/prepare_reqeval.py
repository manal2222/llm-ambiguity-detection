# Prepare ReqEval (Abualhaija et al., 2020) at requirement level, keeping the official split.
# Raw rows are pronoun occurrences. Steps: (1) strip <referential> tags, (2) map NOCUOUS to
# Ambiguous and INNOCUOUS to Unambiguous, (3) group occurrences of the same sentence ID
# (suffix -N removed); a sentence is ambiguous if any occurrence is ambiguous.
# Usage: python3 prepare_reqeval.py  (reads raw/training.xlsx and raw/test.xlsx, writes prepared/)
import os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, PREPARED, SPLITS = (os.path.join(HERE, d) for d in ("raw", "prepared", "splits"))
TRAIN, TEST, OUT = os.path.join(RAW, "training.xlsx"), os.path.join(RAW, "test.xlsx"), PREPARED
os.makedirs(OUT, exist_ok=True)
LABELS = {"NOCUOUS": "Ambiguous", "INNOCUOUS": "Unambiguous"}


def prepare(path, name):
    df = pd.read_excel(path, dtype=str)
    df["Detected as"] = df["Detected as"].str.strip().str.upper()
    bad = set(df["Detected as"]) - set(LABELS)
    assert not bad, f"unexpected labels: {bad}"
    df["sentence"] = df["Sentence"].str.replace(r"</?referential>", "", regex=True)
    df["base_id"] = df["ID"].str.replace(r"-\d+$", "", regex=True)
    df["lab"] = df["Detected as"].map(LABELS)
    out = (df.groupby("base_id", sort=False)
             .agg(source_id=("ID", "; ".join), sentence=("sentence", "first"),
                  label=("lab", lambda s: "Ambiguous" if (s == "Ambiguous").any() else "Unambiguous"))
             .reset_index(drop=True))
    print(f"{name}: {len(df)} pronoun rows -> {len(out)} requirements {out['label'].value_counts().to_dict()}")
    out.to_excel(os.path.join(OUT, f"ReqEval_{name}_prepared.xlsx"), index=False)
    return out


tr, te = prepare(TRAIN, "training"), prepare(TEST, "test")
shared = set(tr["sentence"]) & set(te["sentence"])
print(f"sentences present in both splits (kept to preserve the official split): {len(shared)}")
