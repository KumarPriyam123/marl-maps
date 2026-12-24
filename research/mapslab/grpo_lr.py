"""Closeout step 2: GRPO reader learning-rate sweep (section A7).

Inputs: results/step13_grpo_lr_summary.json (E1 sweep at 1e-5, 3e-5 = original Step 6a, 1e-4), and, only if a new
learning rate wins, results/step13_grpo_lr_eval.csv (tuned GRPO reader on the replayed Step 8 pools, t1 and t3),
compared with results/step11_sft_eval.csv (SFT reader).
Kill rule (2026-12-24 panel): if SFT's lead over the tuned GRPO reader disappears (primary cell: trained query agent's
pools, queries shown, t1; SFT − tuned GRPO 95% CI not above 0), the headline becomes baseline-selection sensitivity.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data
from .terse import _strat

SUMMARY, FILE, S11 = "step13_grpo_lr_summary.json", "step13_grpo_lr_eval.csv", "step11_sft_eval.csv"
S, GT = "1.5B_sft", "1.5B_grpo_tuned"
KEY = ["block", "set", "view", "id"]
PRIMARY = "pools_grpo/shown"


def _read(name):
    return pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})


def compare(s11, s13):
    out = {}
    for t in (1, 3):
        a = s11[(s11.reader == S) & (s11.t == t)].set_index(KEY).f1
        b = s13[(s13.reader == GT) & (s13.t == t)].set_index(KEY).f1
        d = (a - b).dropna().rename("d").reset_index()
        for (src, view), g in d.groupby(["set", "view"]):
            x = g.d.astype(float).values[:, None] * 100
            bo = _strat(x, g.block.values)[:, 0]
            out[f"{src}/{view}/t{t}"] = {"n": int(len(g)), "sft_minus_tuned_grpo": round(float(x.mean()), 2),
                                         "ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)],
                                         "F1_sft": round(100 * float(a.reindex(g.set_index(KEY).index).mean()), 2),
                                         "F1_tuned_grpo": round(100 * float(b.reindex(g.set_index(KEY).index).mean()), 2)}
    return out


def analyse(summary=None, s11=None, s13=None):
    if summary is None:
        if not data.exists(SUMMARY):
            return None, []
        with open(data.path(SUMMARY)) as f:
            summary = json.load(f)
    e = summary["E1"]
    out = {"E1": e, "chosen_lr": summary["meta"]["chosen_lr"], "new_run_wins": summary["meta"]["new_run_wins"]}
    md = ["## A7 · GRPO reader learning-rate sweep (closeout step 2)", "",
          "GRPO reader at 1e-5, 3e-5 (original Step 6a run, reused) and 1e-4, chosen like the SFT reader: highest greedy "
          "F1 on 300 held-out TRAIN questions, final checkpoint. Kill rule: if SFT's lead over the tuned GRPO reader "
          "disappears, the headline becomes baseline-selection sensitivity.", "",
          "| LR | E1 F1 | E1 EM |", "|---|---|---|"]
    md += [f"| {lr} | {v['F1']:.2f} | {v['EM']:.2f} |" for lr, v in e["grpo"].items()]
    md += ["", f"Untrained E1 F1 {e['untrained']['F1']:.2f}; SFT (Step 11, lr 1e-4) 71.53. Chosen GRPO lr: {out['chosen_lr']}."]
    if not out["new_run_wins"]:
        out["verdict"] = "original learning rate selected: the Step 11 SFT − GRPO comparison stands unchanged"
    else:
        if s13 is None:
            if not (data.exists(FILE) and data.exists(S11)):
                out["verdict"] = "new learning rate selected; fresh-question reads missing"
                return out, md + ["", f"Verdict: {out['verdict']}.", ""]
            s11, s13 = _read(S11), _read(FILE)
        out["cells"] = c = compare(s11, s13)
        p = c.get(f"{PRIMARY}/t1")
        out["verdict"] = ("SFT lead persists against the tuned GRPO reader" if p and p["ci95"][0] > 0 else
                          "SFT lead disappears after tuning GRPO: headline becomes baseline-selection sensitivity")
        md += ["", "| Pools / view / t | n | SFT | tuned GRPO | SFT − tuned GRPO |", "|---|---|---|---|---|"]
        md += [f"| {k} | {v['n']} | {v['F1_sft']:.2f} | {v['F1_tuned_grpo']:.2f} | {v['sft_minus_tuned_grpo']:+.2f} "
               f"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] |" for k, v in c.items()]
    md += ["", f"Verdict: {out['verdict']}.", ""]
    return out, md
