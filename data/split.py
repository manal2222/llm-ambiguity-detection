# Assign row IDs (1..N) and split each prepared dataset into development (80%) and test (20%),
# stratified by label with seed 42. ReqEval keeps its official split (training used as development).
# Usage: python3 split.py  (reads prepared/, writes splits/)
# Output per dataset: <name>_split.csv (id, split, label; no requirement text) and
# <name>_development.xlsx / <name>_test.xlsx (id, text, label), which contain requirement text.
import os
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, PREPARED, SPLITS = (os.path.join(HERE, d) for d in ("raw", "prepared", "splits"))
PREP, OUT = PREPARED, SPLITS
os.makedirs(OUT, exist_ok=True)
EXPECTED_TEST = {"CA": 152, "PAA": 186, "DAMIR": 22, "QuRE": 199, "ReqEval": 70}


def write(name, dev, test, text_col):
    ids = pd.concat([dev.assign(split="development"), test.assign(split="test")])
    ids[["id", "split", "label"]].to_csv(os.path.join(OUT, f"{name}_split.csv"), index=False)
    for part, d in (("development", dev), ("test", test)):
        d[["id", text_col, "label"]].rename(columns={text_col: "text"}).to_excel(
            os.path.join(OUT, f"{name}_{part}.xlsx"), index=False)
    assert len(test) == EXPECTED_TEST[name], (name, len(test))
    print(f"{name}: development {len(dev)}, test {len(test)} {test['label'].value_counts().to_dict()}")


TEXT_COL = {"CA": "sentence", "PAA": "sentence", "DAMIR": "Context", "QuRE": "requirement"}
for name in ("CA", "PAA", "DAMIR", "QuRE"):
    path = os.path.join(PREP, f"{name}_prepared.xlsx")
    if not os.path.exists(path):
        print(f"{name}: prepared file not found, skipped")
        continue
    df = pd.read_excel(path, dtype=str)
    df.insert(0, "id", [str(i) for i in range(1, len(df) + 1)])
    dev, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    write(name, dev, test, TEXT_COL[name])

tr = pd.read_excel(os.path.join(PREP, "ReqEval_training_prepared.xlsx"), dtype=str)
te = pd.read_excel(os.path.join(PREP, "ReqEval_test_prepared.xlsx"), dtype=str)
for d in (tr, te):
    d.insert(0, "id", [str(i) for i in range(1, len(d) + 1)])
write("ReqEval", tr, te, "sentence")
