"""Closeout step 5: the adaptive system on questions 3000-4999 (section A10).

Pre-registered in research/PREREG_closeout_steps45.md (written before Step 17 ran).
Inputs: results/step17_adaptive_steps.csv (one row per question x t = 0..3: judge verdict/confidence, SFT answer,
tokens and amortised seconds of each call), results/step17_adaptive_live.csv (first 100 questions per block run end
to end at batch 1 as fixed t1, fixed t3 and adaptive), results/step17_legacy3_policy.json (the frozen policy).

Adopt adaptive only if D1 F1(adaptive) − F1(t3) mean >= −0.5, D2 its 95% lo > −1, D3 mean extra searches <= 2.1,
D4 live paired seconds adaptive − t3 mean < 0, D5 F1(adaptive) − F1(matched random) 95% lo > 0.
Block-stratified paired bootstrap, 10,000 resamples, seed 0.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import controllers as C
from . import data
from .confirm import _boot, _ci

STEPS, LIVE, POLICY = "step17_adaptive_steps.csv", "step17_adaptive_live.csv", "step17_legacy3_policy.json"
KEY = ["block", "id"]
TMAX = 3
SEARCH_CAP = 0.7 * TMAX


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    for c in ("gold_covered", "verdict", "dup_last"):
        if c in d:
            d[c] = d[c].astype(str).str.lower().map({"true": True, "false": False})
    return d


def stop_prob(d, pol):
    c = d.conf.astype(float).fillna(0.5).clip(1e-6, 1 - 1e-6)
    x = np.c_[d.t.astype(float), np.log(c / (1 - c)), d.n_new_last.astype(float)]
    z = ((x - np.array(pol["mean"])) / np.array(pol["scale"])) @ np.array(pol["coef"]) + pol["intercept"]
    return 1 / (1 + np.exp(-z))


def _pick(d, mask):
    d = d.assign(_s=np.asarray(mask) | (d.t == TMAX)).sort_values(KEY + ["t"])
    return d[d._s].groupby(KEY).head(1).set_index(KEY)


def costs(d, picks, judged):
    """Per question: tokens and amortised seconds up to the stop step; judge calls at every t < stop (and at the
    stop step itself when it is < TMAX) if ``judged``."""
    stop = picks.t.rename("stop")
    x = d.join(stop, on=KEY)
    upto = x[x.t <= x.stop]
    tok = upto.groupby(KEY).query_tok.sum() + picks.read_tok
    sec = upto.groupby(KEY).retr_sec.sum() + upto.groupby(KEY).query_sec.sum() + picks.read_sec
    calls = picks.t + 1
    if judged:
        j = x[(x.t <= x.stop) & (x.t < TMAX)]
        tok = tok + j.groupby(KEY).judge_tok.sum().reindex(tok.index, fill_value=0)
        sec = sec + j.groupby(KEY).judge_sec.sum().reindex(sec.index, fill_value=0)
        calls = calls + j.groupby(KEY).size().reindex(calls.index, fill_value=0)
    return pd.DataFrame({"tokens": tok, "gpu_sec": sec, "llm_calls": calls})


def _stat(diff):
    diff = diff.dropna()
    blocks = diff.index.get_level_values("block").values
    bo = _boot(diff.values, blocks)
    return {"n": int(len(diff)), "mean": round(float(diff.mean()), 3), "ci95": _ci(bo), "ci90": _ci(bo, 5, 95),
            "by_block": {int(b): round(float(diff[blocks == b].mean()), 3) for b in np.unique(blocks)}}


def _summ(p, c=None):
    r = {"F1": round(100 * float(p.f1.mean()), 2), "EM": round(100 * float(p.em.mean()), 2),
         "mean_extra_searches": round(float(p.t.mean()), 3)}
    if c is not None:
        r.update(mean_llm_calls=round(float(c.llm_calls.mean()), 3), mean_tokens=round(float(c.tokens.mean()), 1),
                 mean_gpu_sec_amortised=round(float(c.gpu_sec.mean()), 4))
    return r


def analyse(steps=None, live=None, pol=None):
    if steps is None:
        if not (data.exists(STEPS) and data.exists(POLICY)):
            return None, []
        steps = _read(STEPS)
        live = _read(LIVE) if data.exists(LIVE) else None
        with open(data.path(POLICY)) as f:
            pol = json.load(f)
    d = steps.sort_values(KEY + ["t"]).reset_index(drop=True)
    d["p"] = stop_prob(d, pol)
    if "p_stop" in d:
        assert np.allclose(d.p, d.p_stop, atol=1e-4), "logged stop probabilities differ from the frozen policy"
    sysp = {"fixed t1": _pick(d, d.t == 1), "fixed t3": _pick(d, d.t == TMAX),
            "adaptive": _pick(d, d.p >= pol["theta"]), "judge stop (reference)": _pick(d, d.verdict == True)}  # noqa: E712
    cost = {k: costs(d, p, judged=k.startswith(("adaptive", "judge"))) for k, p in sysp.items()}
    ad = sysp["adaptive"]
    # matched random: adaptive's search counts dealt at random (controllers.random_matched, 200 deals, seed 0)
    tst = d.assign(id=d.block.astype(str) + "|" + d.id, t=d.t.astype(float))[["id", "t", "f1", "em"]]
    rnd = C.random_matched(tst, ad.t.values)
    rnd[["block", "id"]] = rnd.id.str.split("|", n=1, expand=True)
    rnd["block"] = rnd.block.astype(int)
    rnd = rnd.set_index(KEY)
    sysp["matched random"] = rnd
    out = {"policy": {k: pol[k] for k in ("features", "theta", "lambda")}, "n": int(len(ad)),
           "systems": {k: _summ(p, cost.get(k)) for k, p in sysp.items()},
           "adaptive_stop_t_counts": {int(k): int(v) for k, v in ad.t.value_counts().sort_index().items()}}
    f1 = lambda p: p.f1.astype(float) * 100
    out["adaptive_minus_t3"] = _stat(f1(ad) - f1(sysp["fixed t3"]).reindex(ad.index))
    out["adaptive_minus_t1"] = _stat(f1(ad) - f1(sysp["fixed t1"]).reindex(ad.index))
    out["adaptive_minus_random"] = _stat(f1(ad) - f1(rnd).reindex(ad.index))
    out["t3_minus_t1"] = _stat(f1(sysp["fixed t3"]) - f1(sysp["fixed t1"]).reindex(sysp["fixed t3"].index))
    if live is not None and len(live):
        lv = live.set_index(KEY)
        sec = {s: g.seconds.astype(float) for s, g in lv.groupby("system")}
        out["live"] = {s: {"n": int(len(g)), "mean_seconds": round(float(g.seconds.mean()), 3),
                           "F1": round(100 * float(g.f1.mean()), 2), "mean_extra_searches": round(float(g.t.mean()), 3),
                           "mean_llm_calls": round(float(g.llm_calls.mean()), 3),
                           "mean_tokens": round(float(g.tokens.mean()), 1)} for s, g in lv.groupby("system")}
        out["live_adaptive_minus_t3_seconds"] = _stat(sec["adaptive"] - sec["fixed_t3"].reindex(sec["adaptive"].index))
        out["live_adaptive_minus_t1_seconds"] = _stat(sec["adaptive"] - sec["fixed_t1"].reindex(sec["adaptive"].index))
        lat_ok = out["live_adaptive_minus_t3_seconds"]["mean"] < 0
    else:
        lat_ok = False
    a3, ar = out["adaptive_minus_t3"], out["adaptive_minus_random"]
    rules = {"D1 F1 deficit vs t3 <= 0.5": a3["mean"] >= -0.5,
             "D2 95% lower bound vs t3 > -1": a3["ci95"][0] > -1,
             f"D3 mean extra searches <= {SEARCH_CAP:.1f}": out["systems"]["adaptive"]["mean_extra_searches"] <= SEARCH_CAP,
             "D4 live latency lower than fixed t3": lat_ok,
             "D5 beats matched random (95% lo > 0)": ar["ci95"][0] > 0}
    out["rules"] = {k: bool(v) for k, v in rules.items()}
    out["adopted"] = all(out["rules"].values())
    beats_t1 = out["adaptive_minus_t1"]["ci95"][0] > 0
    out["verdict"] = ("adaptive stopping ADOPTED" if out["adopted"] else
                      "legacy policy RETIRED for the SFT pipeline" + ("" if beats_t1 else "; fixed t1 stays the cheaper setting"))

    g = lambda r, u="": f"{r['mean']:+.2f}{u} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    md = ["## A10 · Adaptive system on questions 3000-4999 (closeout step 5, pre-registered)", "",
          f"Original query agent + original SFT reader, queries shown; untrained 1.5B judge; frozen legacy 3-feature "
          f"policy (theta {pol['theta']}). Rules in research/PREREG_closeout_steps45.md. n = {out['n']}.", "",
          "| System | F1 | EM | Extra searches | LLM calls | Tokens | GPU s (amortised) |", "|---|---|---|---|---|---|---|"]
    for k, r in out["systems"].items():
        md.append(f"| {k} | {r['F1']:.2f} | {r['EM']:.2f} | {r['mean_extra_searches']:.2f} | "
                  f"{r.get('mean_llm_calls', float('nan')):.2f} | {r.get('mean_tokens', float('nan')):.0f} | "
                  f"{r.get('mean_gpu_sec_amortised', float('nan')):.3f} |")
    md += ["", f"Adaptive stop step counts: {out['adaptive_stop_t_counts']}.",
           f"Adaptive − fixed t3: {g(a3)}; adaptive − fixed t1: {g(out['adaptive_minus_t1'])}; "
           f"adaptive − matched random: {g(ar)}; fixed t3 − t1: {g(out['t3_minus_t1'])} (F1 points)."]
    if "live" in out:
        md += ["Live, batch 1 (" + ", ".join(f"{s}: {v['mean_seconds']:.2f} s, F1 {v['F1']:.2f}" for s, v in out["live"].items())
               + f"); adaptive − fixed t3 {g(out['live_adaptive_minus_t3_seconds'], ' s')}."]
    md += ["Rules: " + "; ".join(f"{k} {'yes' if v else 'no'}" for k, v in out["rules"].items()) + f" → **{out['verdict']}**.", ""]
    return out, md
