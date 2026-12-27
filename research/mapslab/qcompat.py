"""Closeout step 4: query-reader compatibility (section A9).

Pre-registered in research/PREREG_closeout_steps45.md (written before Step 16 ran).
Inputs: results/step16_qcompat_eval.csv (original SFT reader on query seeds 1/2 pools, shown, t1 and t3, questions
1000-2999); results/step11_sft_eval.csv (same reader on the untrained query agent's pools = baseline, and on seed-0
pools); results/step12_qseed{1,2}_eval.csv and step8_fresh_eval.csv (GRPO reader at t1 on seed 1/2 and seed 0 pools).

Q1 query gain with the SFT reader (seed-k pools − untrained-query pools) at t1 and t3; Q2 SFT − GRPO reader at t1 on
seed-k pools; Q3 SFT t3 − t1 on seed-k pools (all, covered at t1). REVERSAL if, for seed 1 or 2, Q1 (t1 or t3) or
Q2 has 95% hi < 0; COMPATIBLE if, for both, Q1 t1 mean >= 2 with lo > 0 and Q2 mean > 0; else WEAK.
Block-stratified paired bootstrap, 10,000 resamples, seed 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .confirm import _boot, _ci, c2_verdict

FILE = "step16_qcompat_eval.csv"
S11, S8 = "step11_sft_eval.csv", "step8_fresh_eval.csv"
SFT, GRPO = "1.5B_sft", "1.5B_grpo"
KEY = ["block", "id"]
NEW = (1, 2)
GAIN_BAR = 2.0


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d[d.view == "shown"] if "view" in d else d


def _col(d, set_, reader, t, col="f1"):
    x = d[(d.set == set_) & (d.reader == reader) & (d.t == t)].set_index(KEY)[col]
    return x.astype(float) * (100 if col in ("f1", "em") else 1)


def _stat(diff):
    diff = diff.dropna()
    blocks = diff.index.get_level_values("block").values
    bo = _boot(diff.values, blocks)
    return {"n": int(len(diff)), "mean": round(float(diff.mean()), 2), "ci95": _ci(bo), "ci90": _ci(bo, 5, 95),
            "by_block": {int(b): round(float(diff[blocks == b].mean()), 2) for b in np.unique(blocks)}}


def seed_tables(new, s11, grpo_t1):
    """dict seed -> {sft eval rows on that seed's pools}; seed 0 from Step 11; plus the base rows."""
    sets = {0: ("pools_grpo", s11)}
    for k in NEW:
        sets[k] = (f"pools_seed{k}", new)
    base = {t: _col(s11, "pools_base", SFT, t) for t in (1, 3)}
    out = {}
    for k, (name, d) in sets.items():
        f1 = {t: _col(d, name, SFT, t) for t in (1, 3)}
        cov = d[(d.set == name) & (d.reader == SFT) & (d.t == 1)].set_index(KEY).gold_covered
        g1 = grpo_t1.get(k)
        r = {"F1_sft": {f"t{t}": round(float(v.mean()), 2) for t, v in f1.items()},
             "coverage_t1": round(100 * float(cov.mean()), 2)}
        for t in (1, 3):
            r[f"Q1_query_gain_t{t}"] = _stat(f1[t] - base[t].reindex(f1[t].index))
        if g1 is not None:
            r["F1_grpo_t1"] = round(float(g1.mean()), 2)
            r["Q2_sft_minus_grpo_t1"] = _stat(f1[1] - g1.reindex(f1[1].index))
        q3 = _stat(f1[3] - f1[1].reindex(f1[3].index))
        q3["verdict"] = c2_verdict(q3)
        r["Q3_sft_t3_minus_t1"] = q3
        ch = (f1[3] - f1[1].reindex(f1[3].index))
        r["Q3_covered_at_t1"] = _stat(ch[cov.reindex(ch.index).fillna(False).astype(bool).values])
        out[k] = r
    out["base"] = {"F1_sft": {f"t{t}": round(float(v.mean()), 2) for t, v in base.items()}}
    return out


def verdict(tab):
    rev = any(tab[k][f"Q1_query_gain_t{t}"]["ci95"][1] < 0 for k in NEW for t in (1, 3)) or \
        any(tab[k]["Q2_sft_minus_grpo_t1"]["ci95"][1] < 0 for k in NEW if "Q2_sft_minus_grpo_t1" in tab[k])
    if rev:
        return "REVERSAL"
    ok = all(tab[k]["Q1_query_gain_t1"]["mean"] >= GAIN_BAR and tab[k]["Q1_query_gain_t1"]["ci95"][0] > 0
             and tab[k].get("Q2_sft_minus_grpo_t1", {"mean": -1})["mean"] > 0 for k in NEW)
    return "COMPATIBLE" if ok else "WEAK"


def analyse(new=None, s11=None, grpo_t1=None):
    if new is None:
        if not (data.exists(FILE) and data.exists(S11)):
            return None, []
        new, s11 = _read(FILE), _read(S11)
        grpo_t1 = {}
        if data.exists(S8):
            grpo_t1[0] = _col(_read(S8), "pools_grpo", GRPO, 1)
        for k in NEW:
            p = f"step12_qseed{k}_eval.csv"
            if data.exists(p):
                grpo_t1[k] = _col(_read(p), f"pools_seed{k}", GRPO, 1)
    tab = seed_tables(new, s11, grpo_t1)
    out = {"by_query_seed": tab, "verdict": verdict(tab)}

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A9 · Query-reader compatibility (closeout step 4, pre-registered)", "",
          "Original SFT reader on the pools of query-agent seeds 0, 1 and 2, queries shown, questions 1000-2999. "
          "Baseline: the same reader on the untrained query agent's pools "
          f"(F1 t1 {tab['base']['F1_sft']['t1']:.2f}, t3 {tab['base']['F1_sft']['t3']:.2f}). "
          "Rules in research/PREREG_closeout_steps45.md.", "",
          "| Query seed | Coverage t1 | SFT F1 t1 | SFT F1 t3 | Query gain t1 | Query gain t3 | SFT − GRPO t1 | t3 − t1 | t3 − t1, covered at t1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in (0,) + NEW:
        r = tab[k]
        q2 = f(r["Q2_sft_minus_grpo_t1"]) if "Q2_sft_minus_grpo_t1" in r else "—"
        md.append(f"| {k} | {r['coverage_t1']:.1f}% | {r['F1_sft']['t1']:.2f} | {r['F1_sft']['t3']:.2f} | "
                  f"{f(r['Q1_query_gain_t1'])} | {f(r['Q1_query_gain_t3'])} | {q2} | "
                  f"{f(r['Q3_sft_t3_minus_t1'])} ({r['Q3_sft_t3_minus_t1']['verdict']}) | {f(r['Q3_covered_at_t1'])} |")
    md += ["", f"Verdict over the new seeds: **{out['verdict']}**.", ""]
    return out, md
