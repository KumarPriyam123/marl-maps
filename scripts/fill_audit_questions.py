"""Fill the `question` column of research/labels/stage0a_audit_sheet.csv from HotpotQA (needs Hugging Face access).

Run from the repo root:  python scripts/fill_audit_questions.py
"""
import pandas as pd
from datasets import load_dataset

SHEET, KEY = "research/labels/stage0a_audit_sheet.csv", "research/labels/stage0a_audit_key.csv"
PARQUET = "hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/distractor/validation/0000.parquet"

ds = load_dataset("parquet", data_files=PARQUET, split="train")
q = dict(zip(ds["id"], ds["question"]))
sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
key = pd.read_csv(KEY, dtype=str, keep_default_na=False).set_index("item")
sheet["question"] = [q[key.at[i, "id"]] for i in sheet["item"]]
sheet[["item", "question", "gold", "answer", "correct"]].to_csv(SHEET, index=False)
print("filled", len(sheet), "rows")
