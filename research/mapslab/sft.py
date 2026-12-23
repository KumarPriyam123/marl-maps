"""Workshop step 4: SFT reader baseline (section A4).

Inputs: results/step11_sft_eval.csv (SFT reader at t1 and t3 + a validation re-read), results/step11_sft_summary.json
(learning-rate sweep on held-out TRAIN questions), results/step8_fresh_eval.csv (untrained and GRPO readers) and
results/step10_terse_eval.csv (terse-prompt untrained reader, t1).

Decision rules (frozen 2026-12-21 by the debate panel; primary cell = trained query agent's pools, queries shown, t1):
- If the GRPO − SFT 90% CI lies wholly within +-2 F1 (checked first), the two are practically equivalent: the reader
  gain comes from fine-tuning on this data, not from GRPO, and the reader seeds are not needed.
- Otherwise a GRPO-specific reader gain is kept only with positive paired evidence (95% CI above 0) against BOTH the terse prompt
  and the SFT reader. Only then are two more reader seeds worth running.
- If SFT − GRPO has a 95% CI above 0, SFT beats GRPO.
- Otherwise the comparison is unresolved.
Block-stratified paired bootstrap (10,000 resamples, seed 0), as in A1 and A3.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data
from .terse import _strat

FILE = "step11_sft_eval.csv"
SUMMARY = "step11_sft_summary.json"
S8, S10 = "step8_fresh_eval.csv", "step10_terse_eval.csv"
U, G, S, TERSE = "1.5B_untrained", "1.5B_grpo", "1.5B_sft", "1.5B_terse"
KEY = ["block", "set", "view", "id"]
EQUIV = 2.0
PRIMARY = "pools_grpo/shown"


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def wide(s8, s11, s10=None, t=1):
    """One row per (block, set, view, id) at read step t, with f1 and words per reader."""
    parts = [s8[(s8.t == t) & s8.reader.isin([U, G])], s11[(s11.t == t) & (s11.reader == S)]]
    if s10 is not None and t == 1:
        parts.append(s10[(s10.t == 1) & (s10.reader == TERSE)])
    d = pd.concat(parts, ignore_index=True)
    w = d.pivot_table(index=KEY, columns="reader", values=["f1", "pred_words"], aggfunc="first")
    w.columns = [f"{v}_{r}" for v, r in w.columns]
    cov = s8[(s8.t == 1) & (s8.reader == U)].set_index(KEY).gold_covered.rename("covered_t1")
    return w.join(cov).dropna(subset=[f"f1_{U}", f"f1_{G}", f"f1_{S}"]).reset_index()


def _ci(v, lo=2.5, hi=97.5):
    return [round(float(np.percentile(v, lo)), 2), round(float(np.percentile(v, hi)), 2)]


def compare(w):
    """Paired contrasts at one read step: GRPO vs SFT, each vs untrained, terse where present."""
    readers = [U, S, G] + ([TERSE] if f"f1_{TERSE}" in w and w[f"f1_{TERSE}"].notna().all() else [])
    x = w[[f"f1_{r}" for r in readers]].astype(float).values * 100
    bo = _strat(x, w.block.values)
    m = x.mean(0)
    i = {r: k for k, r in enumerate(readers)}
    c = lambda a, b: {"mean": round(float(m[i[a]] - m[i[b]]), 2), "ci95": _ci(bo[:, i[a]] - bo[:, i[b]])}
    out = {"n": int(len(x)), **{f"F1_{r.split('_')[1]}": round(float(m[i[r]]), 2) for r in readers},
           "words": {r.split("_")[1]: round(float(w[f"pred_words_{r}"].mean()), 2) for r in readers},
           "sft_minus_untrained": c(S, U), "grpo_minus_untrained": c(G, U), "grpo_minus_sft": c(G, S)}
    out["grpo_minus_sft"]["ci90"] = _ci(bo[:, i[G]] - bo[:, i[S]], 5, 95)
    share = (bo[:, i[S]] - bo[:, i[U]]) / (bo[:, i[G]] - bo[:, i[U]])
    out["share_of_grpo_gain_recovered_by_sft"] = {"mean": round(float((m[i[S]] - m[i[U]]) / (m[i[G]] - m[i[U]])), 3),
                                                  "ci95": [round(float(np.percentile(share, 2.5)), 3),
                                                           round(float(np.percentile(share, 97.5)), 3)]}
    if TERSE in i:
        out["grpo_minus_terse"] = c(G, TERSE)
        out["sft_minus_terse"] = c(S, TERSE)
    return out


def verdict(cell):
    gs = cell["grpo_minus_sft"]
    gt = cell.get("grpo_minus_terse")
    if -EQUIV < gs["ci90"][0] and gs["ci90"][1] < EQUIV:   # checked first: a tiny but detectable gap is no GRPO claim
        return ("GRPO and SFT practically equivalent (90% CI within ±2 F1): the reader gain comes from fine-tuning "
                "on this data, not from GRPO; reader seeds not needed")
    if gs["ci95"][0] > 0 and gt and gt["ci95"][0] > 0:
        return "GRPO-specific reader gain supported (beats both the terse prompt and SFT): run the reader seeds"
    if gs["ci95"][1] < 0:
        return "SFT beats GRPO"
    return "unresolved"


def extra_evidence(s8, s11):
    """t1 -> t3 change on questions covered at t1, per reader, and SFT vs GRPO difference in that change."""
    w1, w3 = wide(s8, s11, t=1), wide(s8, s11, t=3)
    m = w1.merge(w3, on=KEY, suffixes=("_1", "_3"))
    m = m[m.covered_t1_1.astype(bool)]
    out = {}
    for (src, view), g in m.groupby(["set", "view"]):
        x = np.stack([(g[f"f1_{r}_3"] - g[f"f1_{r}_1"]).astype(float).values * 100 for r in (U, S, G)], 1)
        bo = _strat(x, g.block.values)
        mu = x.mean(0)
        out[f"{src}/{view}"] = {"n": int(len(g)),
                                "t3_minus_t1": {r.split("_")[1]: {"mean": round(float(mu[k]), 2), "ci95": _ci(bo[:, k])}
                                                for k, r in enumerate((U, S, G))},
                                "grpo_minus_sft": {"mean": round(float(mu[2] - mu[1]), 2), "ci95": _ci(bo[:, 2] - bo[:, 1])}}
    return out


def validation(s8, s11):
    v = s11[s11.reader.isin([U, G])].merge(s8, on=KEY + ["t", "reader"], suffixes=("", "_s8"))
    if not len(v):
        return None
    return {"n": int(len(v)), "identical_pct": round(100 * float((v.pred.fillna("") == v.pred_s8.fillna("")).mean()), 2)}


def analyse(s8=None, s11=None, s10=None, summary=None):
    if s11 is None:
        if not (data.exists(FILE) and data.exists(S8)):
            return None, []
        s8, s11 = _read(S8), _read(FILE)
        s10 = _read(S10) if data.exists(S10) else None
        if data.exists(SUMMARY):
            with open(data.path(SUMMARY)) as f:
                summary = json.load(f)
    out = {"validation_vs_step8": validation(s8, s11), "cells": {}}
    for (src, view), g in wide(s8, s11, s10).groupby(["set", "view"]):
        out["cells"][f"{src}/{view}"] = compare(g)
    out["verdict"] = verdict(out["cells"][PRIMARY]) if PRIMARY in out["cells"] else "primary cell missing"
    out["extra_evidence_covered_t1"] = extra_evidence(s8, s11)
    if summary:
        out["lr_sweep_E1"] = summary.get("E1")
        out["chosen_lr"] = summary.get("meta", {}).get("chosen_lr")

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A4 · SFT reader baseline (workshop step 4)", "",
          "LoRA-SFT reader trained on the same questions, pools, steps and adapter size as the GRPO reader (Step 6a), "
          "cross-entropy on the gold answer. It re-reads the replayed Step 8 pools (fresh questions). Share recovered = "
          "(SFT − untrained) / (GRPO − untrained). Rule: a GRPO-specific gain needs GRPO above both the terse prompt and "
          "SFT (95% CI > 0) on the trained query agent's pools, queries shown; a GRPO − SFT 90% CI within ±2 means "
          "practical equivalence.", ""]
    if summary and summary.get("E1"):
        e = summary["E1"]
        sw = ", ".join(f"{lr}: {v['F1']:.2f}" for lr, v in e["sft"].items())
        md += [f"Learning rate chosen on 300 held-out TRAIN questions (E1 F1; untrained {e['untrained']['F1']:.2f}, "
               f"GRPO {e['grpo']['F1']:.2f}; SFT by LR {sw}) → {out['chosen_lr']}.", ""]
    v = out["validation_vs_step8"]
    if v:
        md += [f"Replay check: the re-read untrained and GRPO readers give the same answer as Step 8 in "
               f"{v['identical_pct']:.1f}% of {v['n']} answers.", ""]
    md += ["| Pools / view (t1) | n | untrained | SFT | GRPO | SFT − untrained | GRPO − SFT (95%) | GRPO − SFT 90% | "
           "share recovered | words U/SFT/GRPO |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in out["cells"].items():
        s, gs, wd = c["share_of_grpo_gain_recovered_by_sft"], c["grpo_minus_sft"], c["words"]
        md.append(f"| {k} | {c['n']} | {c['F1_untrained']:.2f} | {c['F1_sft']:.2f} | {c['F1_grpo']:.2f} | "
                  f"{f(c['sft_minus_untrained'])} | {f(gs)} | [{gs['ci90'][0]:+.2f}, {gs['ci90'][1]:+.2f}] | "
                  f"{s['mean']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] | "
                  f"{wd['untrained']:.1f}/{wd['sft']:.1f}/{wd['grpo']:.1f} |")
    p = out["cells"].get(PRIMARY, {})
    if "grpo_minus_terse" in p:
        md += ["", f"Primary cell against the terse prompt: GRPO − terse {f(p['grpo_minus_terse'])}, "
                   f"SFT − terse {f(p['sft_minus_terse'])}."]
    md += ["", "Extra evidence (t1 → t3 on questions covered at t1):", "",
           "| Pools / view | n | untrained | SFT | GRPO | GRPO − SFT |", "|---|---|---|---|---|---|"]
    for k, c in out["extra_evidence_covered_t1"].items():
        d = c["t3_minus_t1"]
        md.append(f"| {k} | {c['n']} | {f(d['untrained'])} | {f(d['sft'])} | {f(d['grpo'])} | {f(c['grpo_minus_sft'])} |")
    md += ["", f"Verdict: {out['verdict']}.", ""]
    return out, md
