"""Step 8 pre-registered analysis (research/PREREG_step8.md). Section P8 of the report.

Input: results/step8_fresh_eval.csv (one row = block x pool source x view x question x t x reader).
F1 is stored 0-1 and reported in points. Bootstrap: stats.boot_means (10,000 resamples, seed 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, stats

FILE = "step8_fresh_eval.csv"
MIN_EFFECT = 3.0
TRAINED, UNTRAINED = "1.5B_grpo", "1.5B_untrained"


def load(df=None):
    if df is None:
        if not data.exists(FILE):
            return None
        df = pd.read_csv(data.path(FILE), keep_default_na=False, na_values=[""])
    df = df.copy()
    df["gold_covered"] = df.gold_covered.astype(str).str.lower().eq("true")
    df["qid"] = df.block.astype(str) + ":" + df.id.astype(str)
    return df


def _ci(x):
    x = np.asarray(x, dtype=float) * 100
    bo = stats.boot_means(x)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2),
            "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)]}


def _wide(df, src, reader):
    d = df[(df.set == src) & (df.reader == reader)]
    return d.pivot_table(index="qid", columns=["view", "t"], values="f1")


def covered(df, src):
    return sorted(df[(df.set == src) & (df.t == 1) & df.gold_covered].qid.unique())


def q_stat(df, src, reader, ids):
    """Q = (hidden t3 - hidden t1) - (shown t3 - shown t1), per question."""
    w = _wide(df, src, reader).loc[ids]
    return (w[("hidden", 3)] - w[("hidden", 1)]) - (w[("shown", 3)] - w[("shown", 1)])


def verdict(r):
    lo, hi = r["ci95"]
    if lo > 0 and r["mean"] >= MIN_EFFECT:
        return "confirmed"
    if hi < MIN_EFFECT:
        return "refuted"
    return "inconclusive"


def analyse(df=None):
    df = load(df)
    if df is None:
        return None, []
    out = {}
    C = covered(df, "pools_grpo")
    h1 = _ci(q_stat(df, "pools_grpo", TRAINED, C))
    h1["verdict"] = verdict(h1)
    out["H1"] = h1

    def delta(src, reader, view, ids):
        w = _wide(df, src, reader).loc[ids]
        return w[(view, 3)] - w[(view, 1)]
    out["S1_shown_trained_minus_untrained"] = _ci(delta("pools_grpo", TRAINED, "shown", C)
                                                   - delta("pools_grpo", UNTRAINED, "shown", C))
    out["S2_untrained_Q"] = _ci(q_stat(df, "pools_grpo", UNTRAINED, C))
    out["S3_Q_trained_minus_untrained"] = _ci(q_stat(df, "pools_grpo", TRAINED, C)
                                               - q_stat(df, "pools_grpo", UNTRAINED, C))
    Cb = covered(df, "pools_base")
    out["S4_base_pools_Q"] = {rd: _ci(q_stat(df, "pools_base", rd, Cb)) for rd in (TRAINED, UNTRAINED)}
    w = _wide(df, "pools_grpo", TRAINED).loc[C]
    out["S5_hidden_minus_shown"] = {f"t{t}": _ci(w[("hidden", t)] - w[("shown", t)]) for t in (1, 3)}
    out["S6_all_questions_t3_hidden_minus_shown"] = {}
    for src in ("pools_grpo", "pools_base"):
        for rd in (TRAINED, UNTRAINED):
            w = _wide(df, src, rd)
            out["S6_all_questions_t3_hidden_minus_shown"][f"{src}/{rd}"] = _ci(w[("hidden", 3)] - w[("shown", 3)])
    out["S7_H1_by_block"] = {}
    for b, d in df.groupby("block"):
        Cb_ = covered(d, "pools_grpo")
        out["S7_H1_by_block"][int(b)] = _ci(q_stat(d, "pools_grpo", TRAINED, Cb_))
    out["descriptive_F1"] = {f"{s}/{r}/{v}": {int(t): round(100 * g.f1.mean(), 2) for t, g in d.groupby("t")}
                             for (s, r, v), d in df.groupby(["set", "reader", "view"])}

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] (n = {r['n']})"
    md = ["## P8 · Step 8 confirmation on fresh questions (pre-registered)", "",
          f"Questions: {df.qid.nunique()} fresh HotpotQA validation questions "
          f"(blocks {', '.join(str(b) for b in sorted(df.block.unique()))}). Q = change t1→t3 with the query lines "
          "hidden minus with them shown, same pools and questions, in F1 points. Plan: research/PREREG_step8.md.", "",
          f"**H1** (trained reader, trained query agent's pools, covered at t1): {f(h1)} → **{h1['verdict']}** "
          f"(confirmed needs CI lower bound > 0 and mean ≥ {MIN_EFFECT:.0f}; refuted needs CI upper bound < {MIN_EFFECT:.0f}).", "",
          "Secondary (pre-specified, descriptive):", "",
          f"- S1 Step 7 harm, queries shown, trained − untrained Δt1→t3: {f(out['S1_shown_trained_minus_untrained'])}",
          f"- S2 untrained reader Q: {f(out['S2_untrained_Q'])}",
          f"- S3 Q trained − untrained: {f(out['S3_Q_trained_minus_untrained'])}",
          *[f"- S4 untrained query agent's pools, {rd} Q: {f(r)}" for rd, r in out["S4_base_pools_Q"].items()],
          *[f"- S5 hidden − shown F1 at {k} (trained, covered): {f(r)}" for k, r in out["S5_hidden_minus_shown"].items()],
          *[f"- S6 all questions, hidden − shown F1 at t3, {k}: {f(r)}"
            for k, r in out["S6_all_questions_t3_hidden_minus_shown"].items()],
          *[f"- S7 H1 in block {b}: {f(r)}" for b, r in out["S7_H1_by_block"].items()], ""]
    return out, md
