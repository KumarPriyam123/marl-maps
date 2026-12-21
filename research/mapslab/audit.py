"""Workshop step 1: paired audit of saved results (no GPU). Section A1 of the report.

Decision rules frozen by the 2026-12-21 debate (research/runs/research-2026-12-21T07-21-11-205Z-Rtkorl):
withdraw any positive claim whose pooled 95% lower bound is <= 0; call a gain "large" only if the lower
bound is > +5 F1. Step 8 has already been inspected, so everything here except the pre-registered H1 is
post hoc and descriptive.

Bootstrap: 10,000 resamples of questions, drawn within each corpus block (block sizes kept), seed 0.
"""
from __future__ import annotations

import collections
import re
import string

import numpy as np
import pandas as pd

from . import data, stats

FILE = "step8_fresh_eval.csv"
LARGE = 5.0
T, U = "1.5B_grpo", "1.5B_untrained"
GQ, BQ = "pools_grpo", "pools_base"

# (name, (pool source, reader) of the trained side, (pool source, reader) of the baseline side)
CONTRASTS = [
    ("system (trained query + trained reader vs both untrained)", (GQ, T), (BQ, U)),
    ("query agent only, untrained reader", (GQ, U), (BQ, U)),
    ("query agent only, trained reader", (GQ, T), (BQ, T)),
    ("reader only, untrained query agent's pools", (BQ, T), (BQ, U)),
    ("reader only, trained query agent's pools", (GQ, T), (GQ, U)),
]


def _norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _recall(p, g):
    pt, gt = _norm(p).split(), _norm(g).split()
    if not gt:
        return float(not pt)
    return sum((collections.Counter(pt) & collections.Counter(gt)).values()) / len(gt)


def load(df=None):
    if df is None:
        df = pd.read_csv(data.path(FILE), keep_default_na=False, na_values=[""])
    df = df.copy()
    df["gold_covered"] = df.gold_covered.astype(str).str.lower().eq("true")
    df["qid"] = df.block.astype(str) + ":" + df.id.astype(str)
    df["pred"] = df.pred.fillna("").astype(str)
    df["recall"] = [_recall(p, g) for p, g in zip(df.pred, df.gold)]
    df["contains_gold"] = [float(bool(_norm(g)) and _norm(g) in _norm(p)) for p, g in zip(df.pred, df.gold)]
    df["words"] = df.pred.map(lambda p: len(_norm(p).split()))
    return df


def strat_boot(d: pd.Series, blocks: pd.Series, n=stats.N_BOOT, seed=stats.SEED):
    """Means of within-block resamples (block sizes kept)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    total = len(d)
    for b in blocks.unique():
        x = d[blocks == b].values.astype(float)
        idx = rng.integers(0, len(x), size=(n, len(x)))
        out += x[idx].sum(axis=1)
    return out / total


def _ci(diff: pd.Series, blocks: pd.Series, scale=100.0):
    bo = strat_boot(diff, blocks) * scale
    return {"n": int(len(diff)), "mean": round(float(diff.mean() * scale), 2),
            "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)]}


def cell(df, src, reader, view, t, col):
    d = df[(df.set == src) & (df.reader == reader) & (df.view == view) & (df.t == t)]
    return d.set_index("qid")[col]


def contrast(df, a, b, view, t, col):
    x, y = cell(df, *a, view, t, col), cell(df, *b, view, t, col)
    ids = x.index.intersection(y.index)
    return (x.loc[ids] - y.loc[ids]).astype(float)


def blocks_of(idx):
    return pd.Series([i.split(":")[0] for i in idx], index=idx)


def verdict(r, metric="f1"):
    if metric != "f1":
        return ""
    lo = r["ci95"][0]
    return "large gain" if lo > LARGE else "gain holds" if lo > 0 else "WITHDRAW claim" if r["mean"] > 0 else "no gain"


def audit_step8(df=None):
    df = load(df)
    res, md = {}, []
    scale = {"f1": 100, "em": 100, "recall": 100, "contains_gold": 100, "words": 1}
    for name, a, b in CONTRASTS:
        r = res[name] = {}
        for view in ("shown", "hidden"):
            for t in (1, 3):
                for col in ("f1", "em", "recall", "contains_gold", "words"):
                    d = contrast(df, a, b, view, t, col)
                    bl = blocks_of(d.index)
                    entry = _ci(d, bl, scale[col])
                    if col == "f1":
                        entry["by_block"] = {k: _ci(d[bl == k], bl[bl == k]) for k in sorted(bl.unique())}
                        entry["verdict"] = verdict(entry)
                    r[f"{view}/t{t}/{col}"] = entry
            # hidden-minus-shown interaction of this contrast at t1 and t3
        for t in (1, 3):
            d = contrast(df, a, b, "hidden", t, "f1") - contrast(df, a, b, "shown", t, "f1")
            r[f"interaction_hidden_minus_shown/t{t}/f1"] = _ci(d, blocks_of(d.index))
    cov = {}
    for t in (1, 3):
        g = df[(df.set == GQ) & (df.reader == U) & (df.view == "shown") & (df.t == t)].set_index("qid").gold_covered
        bq = df[(df.set == BQ) & (df.reader == U) & (df.view == "shown") & (df.t == t)].set_index("qid").gold_covered
        d = g.astype(float) - bq.loc[g.index].astype(float)
        cov[f"t{t}"] = {**_ci(d, blocks_of(d.index)), "grpo_pct": round(100 * g.mean(), 2),
                        "base_pct": round(100 * bq.mean(), 2)}
        cov[f"t{t}"]["verdict"] = "gain holds" if cov[f"t{t}"]["ci95"][0] > 0 else "WITHDRAW claim"
    res["coverage_gain_points"] = cov

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md += ["## A1 · Paired audit of the fresh-question results (workshop step 1, post hoc)", "",
           f"Step 8 data, {df.qid.nunique()} fresh questions in 2 corpus blocks. Paired differences, 95% CI from "
           "10,000 bootstrap resamples drawn within blocks. Rule (frozen 2026-12-21): a positive F1 claim is withdrawn "
           f"if its pooled lower bound is ≤ 0; \"large\" needs a lower bound above +{LARGE:.0f}.", "",
           "F1 gains at one extra search (t1), queries shown (the deployed condition):", "",
           "| Contrast | F1 gain | block 1000 | block 2000 | Verdict | EM gain | answer words | token recall | gold in answer |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, *_ in CONTRASTS:
        r = res[name]
        e = r["shown/t1/f1"]
        bb = list(e["by_block"].values())
        md.append(f"| {name} | {f(e)} | {f(bb[0])} | {f(bb[1])} | {e['verdict']} | {f(r['shown/t1/em'])} | "
                  f"{f(r['shown/t1/words'])} | {f(r['shown/t1/recall'])} | {f(r['shown/t1/contains_gold'])} |")
    md += ["", f"Supporting-title coverage, trained vs untrained query agent: t1 {cov['t1']['grpo_pct']:.1f}% vs "
               f"{cov['t1']['base_pct']:.1f}%, gain {f(cov['t1'])} points ({cov['t1']['verdict']}); t3 "
               f"{cov['t3']['grpo_pct']:.1f}% vs {cov['t3']['base_pct']:.1f}%, gain {f(cov['t3'])}.", "",
           "Same contrasts in the other conditions (F1):", "",
           "| Contrast | shown t3 | hidden t1 | hidden t3 | hidden − shown, t1 | hidden − shown, t3 |", "|---|---|---|---|---|---|"]
    for name, *_ in CONTRASTS:
        r = res[name]
        md.append(f"| {name} | {f(r['shown/t3/f1'])} | {f(r['hidden/t1/f1'])} | {f(r['hidden/t3/f1'])} | "
                  f"{f(r['interaction_hidden_minus_shown/t1/f1'])} | {f(r['interaction_hidden_minus_shown/t3/f1'])} |")
    md.append("")
    return res, md


def audit_original_t1_t3():
    """The original 200-question trained-pipeline change from t1 to t3 (Step 6c, questions 800-999)."""
    p = data.load_pipelines()["1.5B_grpo"].test
    w = p.pivot_table(index="id", columns="t", values="f1")
    d = (w[3] - w[1]).astype(float)
    bo = stats.boot_means(d.values) * 100
    r = {"n": int(len(d)), "mean": round(100 * d.mean(), 2),
         "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)]}
    md = [f"Original held-out questions 800-999, trained pipeline, F1 change t1→t3 (all 200): "
          f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}].", ""]
    return r, md


def controller_note():
    import sklearn
    return {"sklearn": sklearn.__version__}, [
        "Value-regression controller: between abc0f30 (54.84) and c32fab9 (54.41) only the three value-regression "
        "rows changed, with identical code and inputs; it is the one controller fitted with "
        "HistGradientBoostingRegressor, so the scikit-learn version of the machine that ran the report is the "
        f"likely cause. This report was run with scikit-learn {sklearn.__version__}.", ""]


def run():
    if not data.exists(FILE):
        return None, []
    r, md = audit_step8()
    o, m2 = audit_original_t1_t3()
    c, m3 = controller_note()
    r["original_200_t1_to_t3"] = o
    r["controller_env"] = c
    return r, md + m2 + m3
