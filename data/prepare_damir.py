# Prepare DAMIR-PURE (Ezzini et al., 2022) at context level.
# Raw rows are candidate-antecedent tests. Steps: (1) drop exact duplicate rows,
# (2) map AckUnack to binary labels (Ack and Unack are both ambiguous),
# (3) group rows into pronoun occurrences, then into contexts (ambiguous if any pronoun is ambiguous).
# Usage: python3 prepare_damir.py  (reads raw/DAMIR-PURE.xlsx, writes prepared/)
import os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, PREPARED, SPLITS = (os.path.join(HERE, d) for d in ("raw", "prepared", "splits"))
SRC, OUT = os.path.join(RAW, "DAMIR-PURE.xlsx"), PREPARED
os.makedirs(OUT, exist_ok=True)
LABELS = {"Unambiguous": "Unambiguous", "Ack": "Ambiguous", "Unack": "Ambiguous"}


def key(text):
    # Grouping key only: ignores case, spacing, punctuation and encoding artifacts,
    # so near-identical copies of the same context are merged. The first raw variant is kept.
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


df = pd.read_excel(SRC, dtype=str)
print(f"raw rows: {len(df)}")
df = df.drop_duplicates().reset_index(drop=True)
print(f"after dropping exact duplicates: {len(df)}")
bad = set(df["AckUnack"]) - set(LABELS)
assert not bad, f"unexpected AckUnack values: {bad}"
df["_k"] = df["Context"].map(key)
df["_lab"] = df["AckUnack"].map(LABELS)

pron = (df.groupby(["_k", "Pronoun", "Position"], sort=False)
          .agg(Context=("Context", "first"),
               label=("_lab", lambda s: "Ambiguous" if (s == "Ambiguous").any() else "Unambiguous"))
          .reset_index())
print(f"pronoun occurrences: {len(pron)}")
ctx = (pron.groupby("_k", sort=False)
           .agg(Context=("Context", "first"),
                label=("label", lambda s: "Ambiguous" if (s == "Ambiguous").any() else "Unambiguous"))
           .reset_index(drop=True))
# Manual correction applied in the study: a missing sentence boundary in one context.
fix = ctx["Context"].str.contains("must be selected before it is duplicated The user", regex=False)
assert fix.sum() == 1
ctx.loc[fix, "Context"] = ctx.loc[fix, "Context"].str.replace(
    "duplicated The user", "duplicated. The user", regex=False)
print(f"contexts: {len(ctx)} {ctx['label'].value_counts().to_dict()}")
ctx.to_excel(os.path.join(OUT, "DAMIR_prepared.xlsx"), index=False)
