"""Workshop step 5: query-agent seed replication (section A5).

Inputs: results/step12_qseed{1,2}_{traj,eval}.csv and _summary.json (new training seeds, t1 on the fresh questions),
results/step8_fresh_traj.csv and step8_fresh_eval.csv (untrained query agent = baseline; seed 0 = pools_grpo).

Decision rules (frozen 2026-12-21 by the debate panel): question IDs and corpora frozen, training seed varies
optimisation and rollout randomness only. Every one of the three runs must reach at least +5 points of gold coverage
and +2 F1 with the fixed base (untrained) reader, versus the untrained query agent, queries shown, t1. Any run below
either bar defeats the stability claim; if the fixed-reader F1 benefit misses in two or more runs, the result becomes
an instability / failed-replication finding. Block-stratified paired bootstrap (10,000 resamples, seed 0).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data
from .terse import _strat

S8T, S8E = "step8_fresh_traj.csv", "step8_fresh_eval.csv"
SEEDS = (1, 2)
COV_BAR, F1_BAR = 5.0, 2.0
U, G = "1.5B_untrained", "1.5B_grpo"
KEY = ["block", "id"]


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def _ci(v):
    return [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]


def runs(s8t, s8e, new):
    """dict seed -> (traj at t1, eval shown t1) with seed 0 taken from Step 8; plus the baseline."""
    t1 = s8t[s8t.t == 1]
    e1 = s8e[(s8e.t == 1) & (s8e.view == "shown")]
    out = {0: (t1[t1.set == "pools_grpo"], e1[e1.set == "pools_grpo"])}
    for s, (tj, ev) in new.items():
        out[s] = (tj, ev[(ev.t == 1) & (ev.view == "shown")])
    return (t1[t1.set == "pools_base"], e1[e1.set == "pools_base"]), out


def contrast(base, run):
    """Coverage and per-reader F1 gain of one run over the untrained query agent, paired by question."""
    bt, be = base
    rt, re_ = run
    cov = bt.set_index(KEY).gold_covered.rename("b").to_frame().join(rt.set_index(KEY).gold_covered.rename("r"),
                                                                    how="inner")
    cols = [(cov.r.astype(float) - cov.b.astype(float)).rename("cov")]
    for rd in (U, G):
        b = be[be.reader == rd].set_index(KEY).f1
        r = re_[re_.reader == rd].set_index(KEY).f1
        cols.append((r - b).rename(rd))
    d = pd.concat(cols, axis=1, join="inner").dropna().reset_index()
    x = d[["cov", U, G]].astype(float).values * 100
    bo = _strat(x, d.block.values)
    m = x.mean(0)
    res = {"n": int(len(d)), "coverage_gain": {"mean": round(float(m[0]), 2), "ci95": _ci(bo[:, 0])},
           "f1_gain_base_reader": {"mean": round(float(m[1]), 2), "ci95": _ci(bo[:, 1])},
           "f1_gain_grpo_reader": {"mean": round(float(m[2]), 2), "ci95": _ci(bo[:, 2])},
           "coverage_t1": round(100 * float(cov.r.mean()), 2)}
    res["clears_bars"] = bool(m[0] >= COV_BAR and m[1] >= F1_BAR)
    return res


def verdict(per_seed):
    miss_f1 = [s for s, r in per_seed.items() if r["f1_gain_base_reader"]["mean"] < F1_BAR]
    miss_cov = [s for s, r in per_seed.items() if r["coverage_gain"]["mean"] < COV_BAR]
    if not miss_f1 and not miss_cov:
        return f"stable: all {len(per_seed)} seeds clear +{COV_BAR:g} coverage and +{F1_BAR:g} F1 (fixed base reader)"
    if len(miss_f1) >= 2:
        return f"fixed-reader F1 benefit fails to replicate (below +{F1_BAR:g} in seeds {miss_f1})"
    parts = ([f"coverage below +{COV_BAR:g} in seeds {miss_cov}"] if miss_cov else []) + \
            ([f"F1 below +{F1_BAR:g} in seeds {miss_f1}"] if miss_f1 else [])
    return "stability claim defeated: " + "; ".join(parts)


def analyse(s8t=None, s8e=None, new=None, summaries=None):
    if new is None:
        names = [(s, f"step12_qseed{s}_traj.csv", f"step12_qseed{s}_eval.csv") for s in SEEDS]
        if not (data.exists(S8T) and data.exists(S8E)) or not any(data.exists(e) for _, _, e in names):
            return None, []
        s8t, s8e = _read(S8T), _read(S8E)
        new = {s: (_read(t), _read(e)) for s, t, e in names if data.exists(t) and data.exists(e)}
        summaries = {}
        for s in new:
            p = f"step12_qseed{s}_summary.json"
            if data.exists(p):
                with open(data.path(p)) as f:
                    summaries[s] = json.load(f)
    base, rs = runs(s8t, s8e, new)
    per = {s: contrast(base, r) for s, r in sorted(rs.items())}
    out = {"per_seed": per, "seeds_present": sorted(rs), "complete": all(s in rs for s in (0, *SEEDS))}
    out["verdict"] = verdict(per) if out["complete"] else f"incomplete: seeds present {sorted(rs)}"
    fm = [r["f1_gain_base_reader"]["mean"] for r in per.values()]
    cm = [r["coverage_gain"]["mean"] for r in per.values()]
    out["across_seeds"] = {"coverage_gain_mean": round(float(np.mean(cm)), 2), "coverage_gain_sd": round(float(np.std(cm, ddof=1)), 2) if len(cm) > 1 else None,
                           "f1_gain_mean": round(float(np.mean(fm)), 2), "f1_gain_sd": round(float(np.std(fm, ddof=1)), 2) if len(fm) > 1 else None}
    if summaries:
        out["training"] = {s: {"live_group_rate": v["train"]["live_group_rate"], "zero_signal_steps": v["train"]["zero_signal_steps"],
                               "kl_last": v["train"]["kl_last"], "e1_checkpoints": v["e1_checkpoints"],
                               "seed0_query_match": v["meta"]["seed0_query_match"], "checks": v["meta"]["checks"]}
                           for s, v in summaries.items()}

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A5 · Query-agent seed replication (workshop step 5)", "",
          "GRPO query agent retrained with new training seeds (same questions, corpora, reward and settings as Step 6b); "
          "seed 0 is the original. Gains over the untrained query agent on the fresh questions, one extra search (t1), "
          f"queries shown. Bar: every seed ≥ +{COV_BAR:g} coverage points and ≥ +{F1_BAR:g} F1 with the fixed base reader.", "",
          "| Seed | n | coverage at t1 | coverage gain | F1 gain, base reader | F1 gain, GRPO reader | clears bars |",
          "|---|---|---|---|---|---|---|"]
    for s, r in per.items():
        md.append(f"| {s} | {r['n']} | {r['coverage_t1']:.1f}% | {f(r['coverage_gain'])} | {f(r['f1_gain_base_reader'])} | "
                  f"{f(r['f1_gain_grpo_reader'])} | {'yes' if r['clears_bars'] else 'no'} |")
    a = out["across_seeds"]
    md += ["", f"Across seeds: coverage gain {a['coverage_gain_mean']:+.2f} (SD {a['coverage_gain_sd']}), "
               f"base-reader F1 gain {a['f1_gain_mean']:+.2f} (SD {a['f1_gain_sd']})."]
    if out.get("training"):
        md += ["", "| Seed | informative groups | zero-signal steps | final KL | E1 coverage by checkpoint | seed-0 replay match |",
               "|---|---|---|---|---|---|"]
        for s, v in out["training"].items():
            ck = ", ".join(f"{c['step']}: {c['covered_pct']:.1f}%" for c in v["e1_checkpoints"])
            md.append(f"| {s} | {100 * v['live_group_rate']:.1f}% | {v['zero_signal_steps']} | {v['kl_last']:.3f} | {ck} | "
                      f"{100 * v['seed0_query_match']:.1f}% |")
    md += ["", f"Verdict: {out['verdict']}.", ""]
    return out, md
