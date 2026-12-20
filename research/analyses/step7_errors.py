"""Error analysis of Step 7: answers that got worse from t=1 to t=3 on the trained query agent's pools.

    python research/analyses/step7_errors.py      (from the repo root; writes research/out/step7_errors.md)
"""
import os
import re
import string

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results")


def md_table(df, index=True):
    df = df.reset_index() if index else df
    cell = lambda v: str(v).replace("|", "\\|")
    out = ["| " + " | ".join(cell(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def norm(s):
    s = "".join(c for c in str(s).lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


s7 = pd.read_csv(f"{R}/step7_samepool_eval.csv", keep_default_na=False, na_values=[""])
log = pd.read_csv(f"{R}/step6c_1.5B_grpo_test_steps.csv", keep_default_na=False, na_values=[""])
q = log.pivot(index="id", columns="t", values="query")
qs = log.drop_duplicates("id").set_index("id").question
g = s7[s7.set == "pools_grpo"].copy()
g["cov"] = g.gold_covered.astype(str).str.lower().eq("true")
cov1 = set(g[(g.t == 1) & g["cov"]].id)

lines = ["# Step 7 error analysis: trained query agent's pools, questions covered after one search", ""]
rows = []
for rd in ("1.5B_grpo", "1.5B_untrained"):
    d = g[(g.reader == rd) & g.id.isin(cov1)].pivot(index="id", columns="t", values=["pred", "f1"])
    ch = d[("f1", 3.0)] - d[("f1", 1.0)]
    worse = ch[ch < -1e-9].index
    sw = [i for i in d.index
          if (p3 := norm(d.loc[i, ("pred", 3.0)])) and p3 != norm(d.loc[i, ("pred", 1.0)])
          and p3 in " ".join(norm(q.loc[i, k]) for k in (2, 3))
          and p3 not in norm(qs[i]) and p3 not in norm(q.loc[i, 1])]
    rows.append({"reader": rd, "questions": len(d), "worse": len(worse), "better": int((ch > 1e-9).sum()),
                 "worse, now F1 = 0": int((d[("f1", 3.0)].loc[worse] == 0).sum()),
                 "switched to an entity first named in query 2 or 3": len(sw),
                 "switches worse / better": f"{int((ch.loc[sw] < -1e-9).sum())} / {int((ch.loc[sw] > 1e-9).sum())}",
                 "mean F1 change on switches": round(100 * ch.loc[sw].mean(), 1) if sw else None})
    if rd == "1.5B_grpo":
        detail = [{"gold": g[g.id == i].gold.iloc[0], "answer t1": d.loc[i, ("pred", 1.0)],
                   "answer t3": d.loc[i, ("pred", 3.0)], "query 2": q.loc[i, 2], "query 3": q.loc[i, 3]}
                  for i in worse]
t = pd.DataFrame(rows).set_index("reader").T.rename_axis("measure")
lines += [md_table(t), "", "## The trained reader's worsened answers", "",
          md_table(pd.DataFrame(detail), index=False), ""]
os.makedirs(f"{ROOT}/research/out", exist_ok=True)
open(f"{ROOT}/research/out/step7_errors.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
