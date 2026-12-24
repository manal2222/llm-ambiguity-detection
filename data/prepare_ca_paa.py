# Prepare the CA and PAA datasets (Ezzini et al., 2021) at requirement level.
# Steps: (1) drop duplicate phrase rows, (2) map phrase decisions to binary labels,
# (3) aggregate phrases to requirement level (ambiguous if any phrase is ambiguous),
# (4) remove requirements that appear in both CA and PAA.
# Usage: python3 prepare_ca_paa.py  (reads raw/CA.xlsx and raw/PAA.xlsx, writes prepared/)
import os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, PREPARED, SPLITS = (os.path.join(HERE, d) for d in ("raw", "prepared", "splits"))
CA_PATH, PAA_PATH, OUT = os.path.join(RAW, "CA.xlsx"), os.path.join(RAW, "PAA.xlsx"), PREPARED
os.makedirs(OUT, exist_ok=True)

UNAMBIGUOUS = {"CA": {"1-First Read", "2-Second Read"},
               "PAA": {"1-Verb Attachment", "2-Noun Attachment"}}


def norm(text):
    # Comparison key only: collapse whitespace and lowercase. The first raw variant is kept.
    return re.sub(r"\s+", " ", str(text).strip()).lower()


def to_label(decision, name):
    if decision == "0-Ambiguous":
        return "Ambiguous"
    if decision in UNAMBIGUOUS[name]:
        return "Unambiguous"
    raise ValueError(f"Unexpected decision in {name}: {decision!r}")


def prepare(path, name):
    df = pd.read_excel(path, sheet_name=f"{name}-reconciled", dtype=str)
    print(f"{name}: {len(df)} phrase rows, {df['sentence'].nunique()} distinct sentences (exact text)")
    df["_s"], df["_p"] = df["sentence"].map(norm), df["phrase"].map(norm)
    df = df.drop_duplicates(subset=["_s", "_p", "decision"]).reset_index(drop=True)
    print(f"  after dropping duplicate phrase rows: {len(df)}")

    rows, n_conflicts = [], 0
    for _, g in df.groupby("_s", sort=False):
        labels = []
        for _, pg in g.groupby("_p", sort=False):
            decisions = set(pg["decision"])
            if len(decisions) > 1:
                # Same phrase with contradicting decisions: treated as ambiguous.
                n_conflicts += 1
                labels.append("Ambiguous")
            else:
                labels.append(to_label(decisions.pop(), name))
        rows.append({"source_id": "; ".join(g["id"]), "sentence": g["sentence"].iloc[0],
                     "label": "Ambiguous" if "Ambiguous" in labels else "Unambiguous"})
    out = pd.DataFrame(rows)
    print(f"  requirements: {len(out)} (normalized text), phrase conflicts: {n_conflicts}, "
          f"labels: {out['label'].value_counts().to_dict()}")
    return out


ca, paa = prepare(CA_PATH, "CA"), prepare(PAA_PATH, "PAA")
overlap = set(ca["sentence"].map(norm)) & set(paa["sentence"].map(norm))
print(f"CA/PAA overlap: {len(overlap)}")
for name, df in (("CA", ca), ("PAA", paa)):
    final = df[~df["sentence"].map(norm).isin(overlap)].reset_index(drop=True)
    print(f"{name} final: {len(final)} {final['label'].value_counts().to_dict()}")
    final.to_excel(os.path.join(OUT, f"{name}_prepared.xlsx"), index=False)
