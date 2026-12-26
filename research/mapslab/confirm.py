"""Closeout step 3: reader seeds confirmed on untouched questions 3000-4999 (section A8).

Pre-registered in research/PREREG_closeout.md (written before any of these data existed).
Inputs: results/step15_confirm_eval.csv (untrained + SFT seeds 0-2 + GRPO seeds 0-2, queries shown, t1 and t3, on
the original query agent's pools), results/step14_{sft,grpo}_summary.json (E1 per seed).

C1 primary: seed-averaged SFT − GRPO F1 at t1. Kept only if mean > 1, 95% lower bound > 0, positive in both blocks,
and every leave-one-reader-out mean > 0. Otherwise withdrawn.
C2: SFT t3 − t1 (all questions): gain if 95% lo > +1 and both blocks positive; negligible if 90% CI inside ±1.
C3: SFT t3 − t1 on questions covered at t1: replicated loss only if 95% hi < 0.
Block-stratified paired bootstrap, 10,000 resamples, seed 0.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data
from .terse import _strat

FILE = "step15_confirm_eval.csv"
SFT = [f"1.5B_sft_s{k}" for k in (0, 1, 2)]
GRPO = [f"1.5B_grpo_s{k}" for k in (0, 1, 2)]
U = "1.5B_untrained"
KEY = ["block", "id"]


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def _ci(v, lo=2.5, hi=97.5):
    return [round(float(np.percentile(v, lo)), 2), round(float(np.percentile(v, hi)), 2)]


def wide(d, t, metric="f1"):
    w = d[d.t == t].pivot_table(index=KEY, columns="reader", values=metric, aggfunc="first")
    return w.astype(float) * 100


def _boot(x, blocks):
    return _strat(np.asarray(x, float)[:, None], blocks)[:, 0]


def c1(d):
    w = wide(d, 1)
    blocks = w.index.get_level_values("block").values
    diff = w[SFT].mean(1) - w[GRPO].mean(1)
    bo = _boot(diff.values, blocks)
    loo = {}
    for r in SFT + GRPO:
        s = [x for x in SFT if x != r]
        g = [x for x in GRPO if x != r]
        loo[r] = round(float((w[s].mean(1) - w[g].mean(1)).mean()), 2)
    pairs = {f"{a[-2:]}-{b[-2:]}": round(float((w[a] - w[b]).mean()), 2) for a in SFT for b in GRPO}
    res = {"n": int(len(w)), "mean": round(float(diff.mean()), 2), "ci95": _ci(bo), "ci90": _ci(bo, 5, 95),
           "by_block": {int(b): round(float(diff[blocks == b].mean()), 2) for b in np.unique(blocks)},
           "leave_one_out": loo, "pairwise_sft_minus_grpo": pairs,
           "F1_t1": {r: round(float(w[r].mean()), 2) for r in [U] + SFT + GRPO}}
    res["kept"] = bool(res["mean"] > 1 and res["ci95"][0] > 0 and all(v > 0 for v in res["by_block"].values())
                       and all(v > 0 for v in loo.values()))
    res["equivalent_within_2"] = bool(-2 < res["ci90"][0] and res["ci90"][1] < 2)
    return res


def t3_minus_t1(d, readers, covered_only=False):
    w1, w3 = wide(d, 1), wide(d, 3)
    ch = w3[readers].mean(1) - w1[readers].mean(1)
    if covered_only:
        cov = d[(d.t == 1) & (d.reader == U)].set_index(KEY).gold_covered
        ch = ch[cov.reindex(ch.index).astype(bool).values]
    blocks = ch.index.get_level_values("block").values
    bo = _boot(ch.values, blocks)
    return {"n": int(len(ch)), "mean": round(float(ch.mean()), 2), "ci95": _ci(bo), "ci90": _ci(bo, 5, 95),
            "by_block": {int(b): round(float(ch[blocks == b].mean()), 2) for b in np.unique(blocks)}}


def c2_verdict(r):
    if r["ci95"][0] > 1 and all(v > 0 for v in r["by_block"].values()):
        return "practically meaningful gain"
    if -1 < r["ci90"][0] and r["ci90"][1] < 1:
        return "negligible change"
    return "unresolved"


def analyse(d=None, summaries=None):
    if d is None:
        if not data.exists(FILE):
            return None, []
        d = _read(FILE)
        summaries = {}
        for m in ("sft", "grpo"):
            p = f"step14_{m}_summary.json"
            if data.exists(p):
                with open(data.path(p)) as f:
                    summaries[m] = json.load(f)["E1"]
    d = d[d.view == "shown"] if "view" in d else d
    out = {"C1": c1(d)}
    out["C1"]["verdict"] = "SFT beats GRPO: KEPT" if out["C1"]["kept"] else "SFT beats GRPO: WITHDRAWN"
    out["C2_sft_t3_minus_t1"] = c2 = t3_minus_t1(d, SFT)
    c2["verdict"] = c2_verdict(c2)
    out["C3_sft_covered_t3_minus_t1"] = c3 = t3_minus_t1(d, SFT, covered_only=True)
    c3["verdict"] = "replicated loss" if c3["ci95"][1] < 0 else "loss not replicated"
    out["C4_grpo_t3_minus_t1"] = t3_minus_t1(d, GRPO)
    w3 = wide(d, 3)
    out["C4_F1_t3"] = {r: round(float(w3[r].mean()), 2) for r in [U] + SFT + GRPO}
    if summaries:
        out["E1"] = summaries

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    c = out["C1"]
    md = ["## A8 · Reader seeds on untouched questions 3000-4999 (closeout step 3, pre-registered)", "",
          "Original query agent's pools, queries shown. Six trained readers (SFT and GRPO, seeds 0-2) and the untrained "
          "reader read identical pools. Rules in research/PREREG_closeout.md.", "",
          "| Reader | " + " | ".join(r.replace("1.5B_", "") for r in [U] + SFT + GRPO) + " |",
          "|---|" + "---|" * 7,
          "| F1 t1 | " + " | ".join(f"{c['F1_t1'][r]:.2f}" for r in [U] + SFT + GRPO) + " |",
          "| F1 t3 | " + " | ".join(f"{out['C4_F1_t3'][r]:.2f}" for r in [U] + SFT + GRPO) + " |", ""]
    if out.get("E1"):
        md += ["E1 (300 held-out TRAIN questions) by seed: " + "; ".join(
            f"{m.upper()} " + ", ".join(f"{k}: {v['F1']:.2f}" for k, v in e.items() if k.startswith("seed")) for m, e in out["E1"].items()) + ".", ""]
    md += [f"**C1** seed-averaged SFT − GRPO at t1 (n = {c['n']}): {f(c)}, 90% [{c['ci90'][0]:+.2f}, {c['ci90'][1]:+.2f}]; "
           f"blocks {', '.join(f'{b}: {v:+.2f}' for b, v in c['by_block'].items())}; leave-one-out min "
           f"{min(c['leave_one_out'].values()):+.2f}; pairwise range {min(c['pairwise_sft_minus_grpo'].values()):+.2f} to "
           f"{max(c['pairwise_sft_minus_grpo'].values()):+.2f} → **{c['verdict']}**"
           + (" (also equivalent within ±2)" if c["equivalent_within_2"] else "") + ".",
           f"**C2** SFT t3 − t1, all questions: {f(c2)}, 90% [{c2['ci90'][0]:+.2f}, {c2['ci90'][1]:+.2f}] → {c2['verdict']}.",
           f"**C3** SFT t3 − t1, covered at t1 (n = {c3['n']}): {f(c3)} → {c3['verdict']}.",
           f"C4 GRPO t3 − t1, all questions: {f(out['C4_grpo_t3_minus_t1'])}.", ""]
    return out, md
