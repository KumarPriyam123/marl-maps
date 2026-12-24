"""Closeout step 1: reconcile the reader evidence (section A6, 0 GPU hours).

Regenerates, from saved predictions on the fresh questions (1000-2999), the aggregate and coverage-stratified
tables the 2026-12-24 panel asked for: F1 and EM per reader at t1 and t3, t3 − t1 with intervals (all questions,
covered at t1, not covered at t1), SFT − GRPO at t1 and t3, and answer flips between SFT and GRPO. Also checks that
no saved result touches the confirmation blocks (questions 3000-4999).

Inputs: results/step8_fresh_eval.csv (untrained and GRPO readers), results/step11_sft_eval.csv (SFT reader).
Block-stratified paired bootstrap (10,000 resamples, seed 0); 95% intervals, plus 90% for t3 − t1.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import data
from .terse import _strat

S8, S11 = "step8_fresh_eval.csv", "step11_sft_eval.csv"
U, G, S = "1.5B_untrained", "1.5B_grpo", "1.5B_sft"
NAMES = {U: "untrained", G: "GRPO", S: "SFT"}
KEY = ["block", "set", "view", "id"]
CONFIRM_BLOCKS = (3000, 4000)


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def long(s8, s11):
    d = pd.concat([s8[s8.reader.isin([U, G])], s11[s11.reader == S]], ignore_index=True)
    return d[["block", "set", "view", "id", "t", "reader", "f1", "em", "gold_covered"]]


def _ci(v, lo=2.5, hi=97.5):
    return [round(float(np.percentile(v, lo)), 2), round(float(np.percentile(v, hi)), 2)]


def wide_t(d):
    """One row per (block, set, view, id): f1/em per reader at t1 and t3, and coverage at t1."""
    w = d.pivot_table(index=KEY, columns=["reader", "t"], values=["f1", "em"], aggfunc="first")
    w.columns = [f"{m}_{r}_t{t}" for m, r, t in w.columns]
    cov = d[(d.t == 1) & (d.reader == U)].set_index(KEY).gold_covered.rename("covered_t1")
    return w.join(cov).dropna().reset_index()


def cell(w):
    out = {"n": int(len(w)), "levels": {}, "t3_minus_t1": {}, "sft_minus_grpo": {}}
    for r in (U, G, S):
        out["levels"][NAMES[r]] = {f"{m}_t{t}": round(100 * float(w[f"{m}_{r}_t{t}"].mean()), 2)
                                   for m in ("f1", "em") for t in (1, 3)}
    for name, sub in (("all", w), ("covered_t1", w[w.covered_t1.astype(bool)]), ("not_covered_t1", w[~w.covered_t1.astype(bool)])):
        x = np.stack([(sub[f"f1_{r}_t3"] - sub[f"f1_{r}_t1"]).astype(float).values * 100 for r in (U, G, S)], 1)
        bo = _strat(x, sub.block.values)
        out["t3_minus_t1"][name] = {"n": int(len(sub)), **{NAMES[r]: {"mean": round(float(x[:, k].mean()), 2), "ci95": _ci(bo[:, k]),
                                                                       "ci90": _ci(bo[:, k], 5, 95)} for k, r in enumerate((U, G, S))}}
    for t in (1, 3):
        x = ((w[f"f1_{S}_t{t}"] - w[f"f1_{G}_t{t}"]).astype(float).values * 100)[:, None]
        e = ((w[f"em_{S}_t{t}"] - w[f"em_{G}_t{t}"]).astype(float).values * 100)[:, None]
        bf, be = _strat(x, w.block.values)[:, 0], _strat(e, w.block.values)[:, 0]
        out["sft_minus_grpo"][f"t{t}"] = {"f1": {"mean": round(float(x.mean()), 2), "ci95": _ci(bf)},
                                          "em": {"mean": round(float(e.mean()), 2), "ci95": _ci(be)},
                                          "by_block_f1": {int(b): round(float(x[w.block.values == b].mean()), 2) for b in sorted(w.block.unique())}}
        sc, gc = w[f"em_{S}_t{t}"].astype(bool), w[f"em_{G}_t{t}"].astype(bool)
        out["sft_minus_grpo"][f"t{t}"]["em_flips"] = {"sft_right_grpo_wrong": int((sc & ~gc).sum()),
                                                      "grpo_right_sft_wrong": int((gc & ~sc).sum()),
                                                      "both_right": int((sc & gc).sum()), "both_wrong": int((~sc & ~gc).sum())}
    return out


def confirmation_blocks_untouched(root=None):
    """True if no saved result file holds a block from the confirmation set (questions 3000-4999)."""
    root = root or os.path.join(data.ROOT, "results")
    hits = []
    for f in glob.glob(os.path.join(root, "*.csv")):
        try:
            cols = pd.read_csv(f, nrows=0).columns
            if "block" in cols:
                b = pd.read_csv(f, usecols=["block"]).block
                if b.isin(CONFIRM_BLOCKS).any():
                    hits.append(os.path.basename(f))
        except Exception:  # noqa: BLE001 - unreadable file is reported, not fatal
            hits.append(f"unreadable: {os.path.basename(f)}")
    return {"untouched": not hits, "files_touching": hits}


def analyse(s8=None, s11=None):
    if s11 is None:
        if not (data.exists(S8) and data.exists(S11)):
            return None, []
        s8, s11 = _read(S8), _read(S11)
    w = wide_t(long(s8, s11))
    out = {"cells": {f"{src}/{view}": cell(g) for (src, view), g in w.groupby(["set", "view"])},
           "confirmation_blocks": confirmation_blocks_untouched()}

    f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A6 · Reader evidence reconciled (closeout step 1)", "",
          "Fresh questions 1000-2999, saved predictions only. F1 / EM in points; t3 − t1 over all questions and split by "
          "whether the gold passages were already covered after one search.", "",
          "| Pools / view | reader | F1 t1 | F1 t3 | EM t1 | EM t3 | t3 − t1 all | covered at t1 | not covered at t1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, c in out["cells"].items():
        for r in ("untrained", "GRPO", "SFT"):
            lv, d = c["levels"][r], c["t3_minus_t1"]
            md.append(f"| {k} | {r} | {lv['f1_t1']:.2f} | {lv['f1_t3']:.2f} | {lv['em_t1']:.2f} | {lv['em_t3']:.2f} | "
                      f"{f(d['all'][r])} | {f(d['covered_t1'][r])} | {f(d['not_covered_t1'][r])} |")
    md += ["", "SFT − GRPO (F1 and EM; EM flips = SFT right & GRPO wrong / GRPO right & SFT wrong):", "",
           "| Pools / view | t | F1 | by block | EM | flips |", "|---|---|---|---|---|---|"]
    for k, c in out["cells"].items():
        for t, s in c["sft_minus_grpo"].items():
            fl = s["em_flips"]
            md.append(f"| {k} | {t} | {f(s['f1'])} | {', '.join(f'{b}: {v:+.2f}' for b, v in s['by_block_f1'].items())} | "
                      f"{f(s['em'])} | {fl['sft_right_grpo_wrong']} / {fl['grpo_right_sft_wrong']} |")
    cb = out["confirmation_blocks"]
    md += ["", "Confirmation blocks (questions 3000-4999): " + ("untouched by every saved result." if cb["untouched"]
                                                               else f"TOUCHED in {cb['files_touching']}."), ""]
    return out, md
