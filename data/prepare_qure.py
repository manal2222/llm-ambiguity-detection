# Prepare QuRE (Femmer et al., 2025) at requirement level and keep natural-language requirement sentences.
# Steps: (1) merge rows of the same requirement (one row per weak word; case and whitespace ignored),
# ambiguous if any weak word is labeled defect; (2) keep requirements that contain a directive
# expression AND are complete sentences (a verb, a final period, balanced brackets).
# Usage: python3 prepare_qure.py  (reads raw/QuRE.csv, writes prepared/)
# Read the official .csv directly: opening it in Excel corrupts rows that start with "-".
import os, re
import pandas as pd
import spacy

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, PREPARED, SPLITS = (os.path.join(HERE, d) for d in ("raw", "prepared", "splits"))
SRC, OUT = os.path.join(RAW, "QuRE.csv"), PREPARED
os.makedirs(OUT, exist_ok=True)
DIRECTIVE = re.compile(r"\b(shall|must|should|has to|have to|is to|are to|will)\b", re.IGNORECASE)
nlp = spacy.load("en_core_web_sm")  # results reported with spaCy 3.8 / en_core_web_sm 3.8.0


def norm(text):
    return re.sub(r"\s+", " ", str(text).strip()).lower()


df = pd.read_csv(SRC, dtype=str)
assert set(df["defect"].str.strip().str.lower()) <= {"defect", "ok"}
print(f"raw rows: {len(df)}, distinct requirements (exact text): {df['requirement'].nunique()}")
df["_k"] = df["requirement"].map(norm)
merged = (df.groupby("_k", sort=False)
            .agg(source_id=("id", "; ".join), requirement=("requirement", "first"),
                 label=("defect", lambda s: "Ambiguous" if (s.str.strip().str.lower() == "defect").any()
                        else "Unambiguous"))
            .reset_index(drop=True))
print(f"requirements (case/whitespace ignored): {len(merged)} {merged['label'].value_counts().to_dict()}")


def has_directive(text):
    return bool(DIRECTIVE.search(text))


def is_complete(text):
    t = text.strip()
    has_verb = any(tok.pos_ in ("VERB", "AUX") for tok in nlp(t))
    balanced = t.count("(") == t.count(")") and t.count("[") == t.count("]")
    return has_verb and t.endswith(".") and balanced


merged["directive"] = merged["requirement"].map(has_directive)
merged["complete"] = merged["requirement"].map(is_complete)
print(f"directive: {merged['directive'].sum()}, complete: {merged['complete'].sum()}")
final = merged[merged["directive"] & merged["complete"]].reset_index(drop=True)
print(f"kept: {len(final)} {final['label'].value_counts().to_dict()}, excluded: {len(merged) - len(final)}")
final[["source_id", "requirement", "label"]].to_excel(os.path.join(OUT, "QuRE_prepared.xlsx"), index=False)
