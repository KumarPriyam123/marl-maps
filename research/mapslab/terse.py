"""Workshop step 3: short-answer prompt control and blind semantic audit (section A3).

Inputs: results/step10_terse_eval.csv (terse untrained reader + a validation re-read), results/step8_fresh_eval.csv
(original untrained and GRPO readers), and, once filled in, research/labels/step10_labels_{A,B}.csv.

Decision rules (frozen 2026-12-21 by the debate panel; primary cell = trained query agent's pools, t1):
- If the terse prompt closes at least two-thirds of the original F1 gap in both views AND original-untrained vs
  GRPO semantic accuracy is equivalent within +-3 points (90% CI), call the gain "consistent with format alignment".
- A positive semantic 95% lower bound supports a real (semantic) improvement.
- Otherwise report the uncertainty.
"""
from __future__ import annotations

import os
import re
import string

import numpy as np
import pandas as pd

from . import data, stats

FILE = "step10_terse_eval.csv"
S8 = "step8_fresh_eval.csv"
LABELS = os.path.join(data.ROOT, "research", "labels")
N_LABEL, N_DOUBLE, SEED = 350, 50, 0
CLOSE, EQUIV = 2 / 3, 3.0
B, T, TERSE = "1.5B_untrained", "1.5B_grpo", "1.5B_terse"
KEY = ["block", "set", "view", "id", "t"]


def _norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _read(name):
    return pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})


def wide(s8, s10):
    """One row per (block, set, view, id) at t1 with f1/pred for original, terse and GRPO readers."""
    a = s8[(s8.t == 1) & s8.reader.isin([B, T])].pivot_table(index=KEY, columns="reader", values=["f1", "pred"],
                                                              aggfunc="first")
    a.columns = [f"{v}_{r}" for v, r in a.columns]
    c = s10[(s10.t == 1) & (s10.reader == TERSE)].set_index(KEY)[["f1", "pred"]].add_suffix(f"_{TERSE}")
    return a.join(c, how="inner").reset_index()


def _strat(x, blocks, n=stats.N_BOOT, seed=stats.SEED):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, x.shape[1]))
    for b in np.unique(blocks):
        xb = x[blocks == b]
        idx = rng.integers(0, len(xb), size=(n, len(xb)))
        out += xb[idx].sum(axis=1)
    return out / len(x)


def gap_closure(w):
    x = w[[f"f1_{B}", f"f1_{TERSE}", f"f1_{T}"]].astype(float).values * 100
    bo = _strat(x, w.block.values)
    m = x.mean(0)
    clo = (bo[:, 1] - bo[:, 0]) / (bo[:, 2] - bo[:, 0])
    pct = lambda v: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
    return {"n": int(len(x)), "F1_original": round(m[0], 2), "F1_terse": round(m[1], 2), "F1_grpo": round(m[2], 2),
            "terse_minus_original": {"mean": round(m[1] - m[0], 2), "ci95": pct(bo[:, 1] - bo[:, 0])},
            "grpo_minus_terse": {"mean": round(m[2] - m[1], 2), "ci95": pct(bo[:, 2] - bo[:, 1])},
            "share_of_gap_closed": {"mean": round(float((m[1] - m[0]) / (m[2] - m[0])), 3),
                                    "ci95": [round(float(np.percentile(clo, 2.5)), 3), round(float(np.percentile(clo, 97.5)), 3)]}}


def validation(s8, s10):
    v = s10[s10.reader.isin([B, T])].merge(s8, on=KEY + ["reader"], suffixes=("", "_s8"))
    if not len(v):
        return None
    return {"n": int(len(v)), "identical_pct": round(100 * float((v.pred.fillna("") == v.pred_s8.fillna("")).mean()), 2)}


# --- blind labelling sheets ---------------------------------------------------------------

def make_sheets(s8=None, out=LABELS):
    """Primary cell, queries shown: sample N_LABEL questions where original and GRPO answers differ."""
    s8 = _read(S8) if s8 is None else s8
    d = s8[(s8.set == "pools_grpo") & (s8.view == "shown") & (s8.t == 1) & s8.reader.isin([B, T])]
    w = d.pivot_table(index=["block", "id"], columns="reader", values="pred", aggfunc="first").reset_index()
    q = d.drop_duplicates(["block", "id"]).set_index(["block", "id"]).gold
    w["differ"] = [_norm(a) != _norm(b) for a, b in zip(w[B], w[T])]
    share = float(w.differ.mean())
    dif = w[w.differ]
    # questions are not in the eval CSV; take them from the trajectory log (t0 query = question)
    tj = _read("step8_fresh_traj.csv")
    ques = tj[(tj.t == 0) & (tj.set == "pools_grpo")].set_index(["block", "id"])["query"].str.strip()
    per = {b: int(round(N_LABEL * (dif.block == b).mean())) for b in sorted(dif.block.unique())}
    samp = pd.concat([dif[dif.block == b].sample(n, random_state=SEED) for b, n in per.items()])
    rng = np.random.default_rng(SEED)
    rows = []
    for _, r in samp.iterrows():
        k = (r.block, r.id)
        for rd in (B, T):
            rows.append({"block": r.block, "id": r.id, "reader": rd, "question": ques.get(k, ""),
                         "gold": q.loc[k], "answer": r[rd]})
    sheet = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sheet["item"] = [f"i{n:04d}" for n in rng.permutation(len(sheet))]
    os.makedirs(out, exist_ok=True)
    cols = ["item", "question", "gold", "answer"]
    sheet[["item", "block", "id", "reader"]].to_csv(os.path.join(out, "step10_key.csv"), index=False)
    a = sheet[cols].assign(correct="").sort_values("item")
    a.to_csv(os.path.join(out, "step10_labels_A.csv"), index=False)
    dbl = samp.sample(N_DOUBLE, random_state=SEED + 1)[["block", "id"]]
    bset = sheet.merge(dbl, on=["block", "id"])[cols].assign(correct="").sort_values("item")
    bset.to_csv(os.path.join(out, "step10_labels_B.csv"), index=False)
    meta = {"share_differ": round(share, 4), "n_questions_primary_cell": int(len(w)), "n_differ": int(len(dif)),
            "sampled": int(len(samp)), "double_labelled": N_DOUBLE}
    pd.Series(meta).to_json(os.path.join(out, "step10_meta.json"))
    return meta


def _kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def semantic(out=LABELS):
    fa, fb = os.path.join(out, "step10_labels_A.csv"), os.path.join(out, "step10_labels_B.csv")
    key = os.path.join(out, "step10_key.csv")
    if not (os.path.exists(fa) and os.path.exists(key)):
        return None
    A = pd.read_csv(fa, keep_default_na=False, dtype=str)
    if (A.correct.str.strip() == "").any():
        return {"status": f"labels incomplete: {int((A.correct.str.strip() != '').sum())}/{len(A)} filled"}
    meta = pd.read_json(os.path.join(out, "step10_meta.json"), typ="series")
    k = pd.read_csv(key, dtype={"id": str}).merge(A[["item", "correct"]], on="item")
    k["correct"] = k.correct.astype(int)
    w = k.pivot_table(index=["block", "id"], columns="reader", values="correct")
    d = (w[T] - w[B]).values.astype(float)
    bo = stats.boot_means(d) * meta["share_differ"] * 100
    res = {"n_pairs": int(len(d)), "share_differ": float(meta["share_differ"]),
           "semantic_diff_pts": round(float(d.mean() * meta["share_differ"] * 100), 2),
           "ci90": [round(float(np.percentile(bo, 5)), 2), round(float(np.percentile(bo, 95)), 2)],
           "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)]}
    res["equivalent_within_3"] = bool(-EQUIV < res["ci90"][0] and res["ci90"][1] < EQUIV)
    res["semantic_gain_shown"] = bool(res["ci95"][0] > 0)
    if os.path.exists(fb):
        Bl = pd.read_csv(fb, keep_default_na=False, dtype=str)
        m = Bl[Bl.correct.str.strip() != ""].merge(A[["item", "correct"]], on="item", suffixes=("_b", "_a"))
        if len(m):
            res["kappa"] = round(_kappa(m.correct_a.astype(int), m.correct_b.astype(int)), 3)
            res["kappa_n"] = int(len(m))
    return res


def analyse():
    if not (data.exists(FILE) and data.exists(S8)):
        return None, []
    s8, s10 = _read(S8), _read(FILE)
    w = wide(s8, s10)
    out = {"validation_vs_step8": validation(s8, s10), "cells": {}}
    for (src, view), g in w.groupby(["set", "view"]):
        out["cells"][f"{src}/{view}"] = gap_closure(g)
    out["semantic"] = sem = semantic()
    prim = [out["cells"].get(f"pools_grpo/{v}") for v in ("shown", "hidden")]
    closes = all(c and c["share_of_gap_closed"]["mean"] >= CLOSE for c in prim)
    if sem and "equivalent_within_3" in sem:
        out["verdict"] = ("consistent with format alignment" if closes and sem["equivalent_within_3"] else
                          "semantic improvement supported" if sem["semantic_gain_shown"] else "uncertain")
    else:
        out["verdict"] = f"F1 part: terse prompt {'closes' if closes else 'does not close'} ≥2/3 of the gap in both views; semantic labels pending"

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A3 · Short-answer prompt control (workshop step 3)", "",
          "Untrained 1.5B reader with a frozen terse prompt vs its original prompt and the GRPO reader, on the same "
          "replayed Step 8 pools at t1 (fresh questions). Share of gap closed = (terse − original) / (GRPO − original). "
          "Rule: format alignment needs ≥ 2/3 closed in both views on the trained query agent's pools and semantic "
          "equivalence within ±3 points.", ""]
    v = out["validation_vs_step8"]
    if v:
        md += [f"Replay check: the re-read original and GRPO readers give the same answer as Step 8 in "
               f"{v['identical_pct']:.1f}% of {v['n']} answers.", ""]
    md += ["| Pools / view | n | original | terse | GRPO | terse − original | GRPO − terse | share of gap closed |",
           "|---|---|---|---|---|---|---|---|"]
    for k, c in out["cells"].items():
        s = c["share_of_gap_closed"]
        md.append(f"| {k} | {c['n']} | {c['F1_original']:.2f} | {c['F1_terse']:.2f} | {c['F1_grpo']:.2f} | "
                  f"{f(c['terse_minus_original'])} | {f(c['grpo_minus_terse'])} | {s['mean']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] |")
    if sem and "semantic_diff_pts" in sem:
        md += ["", f"Semantic audit ({sem['n_pairs']} differing pairs, weighted by the {100 * sem['share_differ']:.1f}% "
                   f"disagreement share): GRPO − original {sem['semantic_diff_pts']:+.2f} points, 90% CI "
                   f"[{sem['ci90'][0]:+.2f}, {sem['ci90'][1]:+.2f}], 95% CI [{sem['ci95'][0]:+.2f}, {sem['ci95'][1]:+.2f}]"
                   + (f"; κ = {sem['kappa']:.2f} on {sem['kappa_n']} double-labelled answers" if "kappa" in sem else "") + "."]
    elif sem:
        md += ["", f"Semantic audit: {sem['status']}."]
    md += ["", f"Verdict: {out['verdict']}.", ""]
    return out, md
