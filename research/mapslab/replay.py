"""Workshop step 2: replay of questions 800-999 (section A2). Input results/step9_replay_eval.csv.

Decision rule (frozen 2026-12-21 by the debate panel): a reproducible decrease of at least 4 F1 in the
trained reader's hiding effect, with a paired 95% CI excluding zero, makes pipeline differences a leading
explanation of the Step 7 -> Step 8 shrinkage; an interval spanning both 0 and 4 leaves it unresolved.

Hiding effect Q (per question, F1 points) = (hidden t3 - hidden t1) - (shown t3 - shown t1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, stats

FILE = "step9_replay_eval.csv"
PILOT = "step7_noquery_eval.csv"
MIN_DROP = 4.0
T, U = "1.5B_grpo", "1.5B_untrained"


def load(df=None):
    if df is None:
        df = pd.read_csv(data.path(FILE), keep_default_na=False, na_values=[""], dtype={"penalty": str})
    df = df.copy()
    df["gold_covered"] = df.gold_covered.astype(str).str.lower().eq("true")
    df["cond"] = df.arm + "/p=" + df.penalty.astype(str)
    return df


def _ci(x):
    x = np.asarray(x, dtype=float) * 100
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "ci95": [float("nan"), float("nan")]}
    bo = stats.boot_means(x)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2),
            "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)]}


def q_series(df, cond, reader):
    d = df[(df.cond == cond) & (df.reader == reader)]
    w = d.pivot_table(index="id", columns=["view", "t"], values="f1")
    return (w[("hidden", 3)] - w[("hidden", 1)]) - (w[("shown", 3)] - w[("shown", 1)])


def covered(df, cond):
    d = df[(df.cond == cond) & (df.t == 1)]
    return set(d[d.gold_covered].id)


def reproduction(df, pilot=None):
    """Share of R0 default-penalty answers identical to the Step 7 pilot's answers."""
    if pilot is None:
        if not data.exists(PILOT):
            return None
        pilot = pd.read_csv(data.path(PILOT), keep_default_na=False, na_values=[""])
    pilot = pilot.assign(view=pilot.set.map({"pools_grpo": "shown", "pools_grpo_noquery": "hidden"}))
    pilot = pilot[pilot.t.isin([1, 3])]
    r0 = df[df.cond == "R0/p=default"]
    m = r0.merge(pilot, on=["view", "id", "t", "reader"], suffixes=("", "_pilot"))
    if not len(m):
        return None
    return {"n": int(len(m)), "identical_pct": round(100 * float((m.pred.fillna("") == m.pred_pilot.fillna("")).mean()), 2)}


def subsample_sensitivity(n_sub=200, draws=2000, seed=0, target=8.16):
    """How often a random 200-question subsample of Step 8 gives an H1 estimate >= the pilot's."""
    from . import step8
    if not data.exists(step8.FILE):
        return None
    s8 = step8.load()
    rng = np.random.default_rng(seed)
    qids = np.array(sorted(s8.qid.unique()))
    C = set(step8.covered(s8, "pools_grpo"))
    q = step8.q_stat(s8, "pools_grpo", step8.TRAINED, sorted(C)) * 100
    hits, ests = 0, []
    for _ in range(draws):
        sub = [i for i in rng.choice(qids, n_sub, replace=False) if i in C]
        e = float(q.loc[sub].mean())
        ests.append(e)
        hits += e >= target
    return {"draws": draws, "share_at_or_above_pilot": round(hits / draws, 4),
            "p95_estimate": round(float(np.percentile(ests, 95)), 2), "target": target}


def analyse(df=None, pilot=None):
    if df is None and not data.exists(FILE):
        return None, []
    df = load(df)
    out = {"reproduction_vs_step7": reproduction(df, pilot)}
    C0 = covered(df, "R0/p=default")
    conds = sorted(df.cond.unique(), key=lambda c: (c[:2], c))
    out["Q"] = {c: {rd: _ci(q_series(df, c, rd).reindex(sorted(C0 & set(df[df.cond == c].id))).dropna())
                    for rd in (T, U)} for c in conds}
    ref = q_series(df, "R0/p=default", T)
    out["drop_vs_step7_pipeline"] = {}
    for c in conds:
        if c == "R0/p=default":
            continue
        ids = sorted(C0 & covered(df, c)) if c.startswith("R1") else sorted(C0)
        q = q_series(df, c, T)
        ids = [i for i in ids if i in q.index and i in ref.index]
        r = _ci((ref.loc[ids] - q.loc[ids]).values)
        lo, hi = r["ci95"]
        r["verdict"] = ("pipeline difference is a leading explanation" if r["mean"] >= MIN_DROP and lo > 0 else
                        "pipeline difference ruled out as a >=4 F1 explanation" if hi < MIN_DROP else "unresolved")
        out["drop_vs_step7_pipeline"][c] = r
    r1 = [c for c in conds if c.startswith("R1")]
    if r1:
        C1 = covered(df, r1[0])
        groups = {"retained": sorted(C0 & C1), "entrants": sorted(C1 - C0), "leavers": sorted(C0 - C1)}
        out["eligibility"] = {}
        for g, ids in groups.items():
            src = r1[0] if g != "leavers" else "R0/p=default"
            q = q_series(df, src, T)
            out["eligibility"][g] = _ci(q.reindex(ids).dropna().values)
            out["eligibility"][g]["source"] = src
    out["subsample_sensitivity"] = subsample_sensitivity()

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] (n = {r['n']})"
    md = ["## A2 · Replay of questions 800-999 (workshop step 2)", "",
          "R0 = Step 7's exact pools (logged Step 6c queries replayed), read with Step 8 reader code at each "
          "repetition penalty (\"default\" = Qwen's generation_config, as Step 7 ran). R1 = live trajectories with "
          "the Step 8 code. Q = hiding effect on the t1→t3 F1 change, questions covered at t1 in R0. "
          f"Rule: a drop of ≥ {MIN_DROP:.0f} F1 vs the Step 7 pipeline with CI > 0 makes pipeline differences a "
          "leading explanation.", ""]
    rp = out["reproduction_vs_step7"]
    if rp:
        md += [f"R0 at the default penalty reproduces {rp['identical_pct']:.1f}% of the Step 7 pilot's answers "
               f"({rp['n']} answers).", ""]
    md += ["| Condition | trained reader Q | untrained reader Q |", "|---|---|---|"]
    md += [f"| {c} | {f(v[T])} | {f(v[U])} |" for c, v in out["Q"].items()]
    md += ["", "Drop in the trained reader's Q relative to the Step 7 pipeline (R0 default):", ""]
    md += [f"- {c}: {f(r)} → {r['verdict']}" for c, r in out["drop_vs_step7_pipeline"].items()]
    if "eligibility" in out:
        md += ["", "Covered-set changes under live trajectories (trained reader Q):", ""]
        md += [f"- {g} ({r['source']}): {f(r)}" for g, r in out["eligibility"].items()]
    ss = out["subsample_sensitivity"]
    if ss:
        md += ["", f"Sensitivity: in {ss['draws']} random 200-question subsamples of the Step 8 data, the H1 "
                   f"estimate reached the pilot's +{ss['target']:.2f} in {100 * ss['share_at_or_above_pilot']:.1f}% "
                   f"(95th percentile {ss['p95_estimate']:+.2f})."]
    md.append("")
    return out, md
