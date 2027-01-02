"""Stage 0 GPU checks (research/PREREG_stage0.md).

S0B: Step 18, SFT readers trained and read with query lines hidden vs Step 15's shown SFT readers, questions
3000-4999 (seed-averaged over seeds 0-2). Verdict ADOPT / REJECT / NOT ADOPTED by the pre-registered rule.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data
from .confirm import _boot, _ci, c2_verdict

S15, S18 = "step15_confirm_eval.csv", "step18_hidden_sft_eval.csv"
SHOWN = [f"1.5B_sft_s{k}" for k in (0, 1, 2)]
HIDDEN = [f"1.5B_sft_hidden_s{k}" for k in (0, 1, 2)]
KEY = ["block", "id"]
LOSS_BAR = -0.5


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def _w(d, readers, t, col="f1"):
    x = d[(d.t == t) & d.reader.isin(readers)].pivot_table(index=KEY, columns="reader", values=col, aggfunc="first")
    return x[readers].astype(float) * (100 if col in ("f1", "em") else 1)


def _stat(x):
    x = x.dropna()
    blocks = x.index.get_level_values("block").values
    bo = _boot(x.values, blocks)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2), "ci95": _ci(bo), "ci90": _ci(bo, 5, 95),
            "by_block": {int(b): round(float(x[blocks == b].mean()), 2) for b in np.unique(blocks)}}


def s0b(shown, hidden):
    """shown: Step 15 rows (view shown); hidden: Step 18 rows (view hidden). Same pools, same questions."""
    S1, S3 = _w(shown, SHOWN, 1).mean(1), _w(shown, SHOWN, 3).mean(1)
    H1, H3 = _w(hidden, HIDDEN, 1).mean(1), _w(hidden, HIDDEN, 3).mean(1)
    idx = S1.index.intersection(H3.index)
    S1, S3, H1, H3 = S1[idx], S3[idx], H1[idx], H3[idx]
    cov = hidden[(hidden.t == 1) & (hidden.reader == HIDDEN[0])].set_index(KEY).gold_covered.reindex(idx).astype(bool)
    cov15 = shown[(shown.t == 1) & (shown.reader == SHOWN[0])].set_index(KEY).gold_covered.reindex(idx).astype(bool)
    out = {"n": int(len(idx)), "covered_at_t1_agree_with_step15_pct": round(100 * float((cov == cov15).mean()), 2),
           "F1": {"shown_t1": round(float(S1.mean()), 2), "shown_t3": round(float(S3.mean()), 2),
                  "hidden_t1": round(float(H1.mean()), 2), "hidden_t3": round(float(H3.mean()), 2)},
           "B1_hidden_t3_minus_shown_t3": _stat(H3 - S3),
           "B2_covered_hidden_t3_minus_shown_t1": _stat((H3 - S1)[cov.values]),
           "B3_uncovered_hidden_t3_minus_shown_t3": _stat((H3 - S3)[~cov.values]),
           "hidden_t1_minus_shown_t1": _stat(H1 - S1),
           "hidden_t3_minus_t1": _stat(H3 - H1), "hidden_covered_t3_minus_t1": _stat((H3 - H1)[cov.values]),
           "shown_covered_t3_minus_t1": _stat((S3 - S1)[cov.values])}
    out["hidden_t3_minus_t1"]["verdict"] = c2_verdict(out["hidden_t3_minus_t1"])
    h3, s3 = _w(hidden, HIDDEN, 3).loc[idx], _w(shown, SHOWN, 3).loc[idx]
    out["by_seed_t3_hidden_minus_shown"] = {k: round(float((h3[h] - s3[s]).mean()), 2)
                                            for k, (h, s) in enumerate(zip(HIDDEN, SHOWN))}
    out["words_t3"] = {"shown": round(float(_w(shown, SHOWN, 3, "pred_words").loc[idx].mean(1).mean()), 2),
                       "hidden": round(float(_w(hidden, HIDDEN, 3, "pred_words").loc[idx].mean(1).mean()), 2)}
    b1, b2, b3 = (out[k] for k in ("B1_hidden_t3_minus_shown_t3", "B2_covered_hidden_t3_minus_shown_t1",
                                    "B3_uncovered_hidden_t3_minus_shown_t3"))
    if b1["ci95"][0] > 0 and b2["mean"] >= LOSS_BAR and b3["mean"] >= LOSS_BAR:
        out["verdict"] = "ADOPT hiding"
    elif b1["ci95"][1] < 0:
        out["verdict"] = "REJECT hiding"
    else:
        out["verdict"] = "NOT ADOPTED"
    out["view_for_0f"] = "hidden" if out["verdict"] == "ADOPT hiding" else "shown"
    return out


def analyse(shown=None, hidden=None):
    if shown is None:
        if not (data.exists(S15) and data.exists(S18)):
            return None, []
        shown, hidden = _read(S15), _read(S18)
    shown = shown[shown.view == "shown"] if "view" in shown else shown
    hidden = hidden[hidden.view == "hidden"] if "view" in hidden else hidden
    r = s0b(shown, hidden)
    out = {"S0B": r}
    if data.exists("step18_hidden_sft_summary.json"):
        with open(data.path("step18_hidden_sft_summary.json")) as f:
            out["S0B"]["E1_hidden"] = json.load(f)["E1_hidden"]
    f = lambda x: f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] (n = {x['n']})"
    F = r["F1"]
    md = ["## S0B · Stage 0b: SFT reader trained and read with query lines hidden (Step 18), questions 3000-4999", "",
          "Seed-averaged SFT readers (seeds 0-2) on Step 15's pools. Shown = Step 15 readers (trained and read with "
          "query lines); hidden = Step 18 readers (trained and read with passages only). Rules in research/PREREG_stage0.md. "
          "Questions reused from the closeout confirmation: exploratory.", "",
          "| | t1 | t3 |", "|---|---|---|",
          f"| shown | {F['shown_t1']:.2f} | {F['shown_t3']:.2f} |", f"| hidden | {F['hidden_t1']:.2f} | {F['hidden_t3']:.2f} |", "",
          f"**B1** hidden t3 − shown t3: {f(r['B1_hidden_t3_minus_shown_t3'])}.",
          f"**B2** covered at t1, hidden t3 − shown t1: {f(r['B2_covered_hidden_t3_minus_shown_t1'])} (bar ≥ {LOSS_BAR}).",
          f"**B3** not covered at t1, hidden t3 − shown t3: {f(r['B3_uncovered_hidden_t3_minus_shown_t3'])} (bar ≥ {LOSS_BAR}).",
          f"Hidden t1 − shown t1: {f(r['hidden_t1_minus_shown_t1'])}. Hidden t3 − t1: {f(r['hidden_t3_minus_t1'])} → "
          f"{r['hidden_t3_minus_t1']['verdict']}. Covered at t1, t3 − t1: hidden {f(r['hidden_covered_t3_minus_t1'])}, "
          f"shown {f(r['shown_covered_t3_minus_t1'])}.",
          "By seed, t3 hidden − shown: " + ", ".join(f"s{k} {v:+.2f}" for k, v in r["by_seed_t3_hidden_minus_shown"].items())
          + f". Words at t3: shown {r['words_t3']['shown']:.2f}, hidden {r['words_t3']['hidden']:.2f}.",
          f"→ **{r['verdict']}**; 0f uses the {r['view_for_0f']} view.", ""]
    return out, md


S19 = "step19_realpool_sft_eval.csv"
S19B = "step19_realpool_sft_s12_eval.csv"          # seeds 1, 2 (second run)
REALPOOL = [f"1.5B_sft_realpool_s{k}" for k in (0, 1, 2)]
CONTRIB_BAR = 1.0


def s0f(shown, hidden, real):
    """real: Step 19 rows (view shown). Control = the better (by mean t3 F1) of the seed-avg shown and hidden readers."""
    S1, S3 = _w(shown, SHOWN, 1).mean(1), _w(shown, SHOWN, 3).mean(1)
    H3 = _w(hidden, HIDDEN, 3).mean(1)
    readers = [r for r in REALPOOL if r in set(real.reader)]
    R1, R3 = _w(real, readers, 1).mean(1), _w(real, readers, 3).mean(1)
    idx = S3.index.intersection(H3.index).intersection(R3.index)
    S1, S3, H3, R1, R3 = S1[idx], S3[idx], H3[idx], R1[idx], R3[idx]
    ctrl_name, C3 = ("hidden", H3) if H3.mean() > S3.mean() else ("shown", S3)
    cov = real[(real.t == 1) & (real.reader == readers[0])].set_index(KEY).gold_covered.reindex(idx).astype(bool)
    out = {"n": int(len(idx)), "real_pool_seeds": readers, "control": ctrl_name,
           "F1": {"real_t1": round(float(R1.mean()), 2), "real_t3": round(float(R3.mean()), 2),
                  "shown_t1": round(float(S1.mean()), 2), "shown_t3": round(float(S3.mean()), 2),
                  "hidden_t3": round(float(H3.mean()), 2)},
           "F0_real_t3_minus_control_t3": _stat(R3 - C3),
           "real_t1_minus_shown_t1": _stat(R1 - S1), "real_t3_minus_shown_t3": _stat(R3 - S3),
           "real_t3_minus_t1": _stat(R3 - R1), "real_covered_t3_minus_t1": _stat((R3 - R1)[cov.values])}
    f0 = out["F0_real_t3_minus_control_t3"]
    if f0["mean"] >= CONTRIB_BAR and f0["ci95"][0] > 0:
        out["verdict"] = "CONTRIBUTION" + ("" if len(readers) >= 3 else " (seed 0 only: run seeds 1, 2 before a claim)")
    elif f0["ci95"][1] < CONTRIB_BAR:
        out["verdict"] = "NOT A CONTRIBUTION"
    else:
        out["verdict"] = "UNRESOLVED"
    return out


def analyse_f(shown=None, hidden=None, real=None):
    if shown is None:
        if not all(data.exists(x) for x in (S15, S18, S19)):
            return None, []
        shown, hidden, real = _read(S15), _read(S18), _read(S19)
        if data.exists(S19B):
            real = pd.concat([real, _read(S19B)], ignore_index=True)
    shown = shown[shown.view == "shown"] if "view" in shown else shown
    hidden = hidden[hidden.view == "hidden"] if "view" in hidden else hidden
    real = real[real.view == "shown"] if "view" in real else real
    r = s0f(shown, hidden, real)
    f = lambda x: f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] (n = {x['n']})"
    F = r["F1"]
    md = ["## S0F · Stage 0f: SFT reader trained on real query-agent pools (Step 19), questions 3000-4999", "",
          f"Real-pool reader ({', '.join(x.replace('1.5B_', '') for x in r['real_pool_seeds'])}), queries shown, on Step 15's pools. "
          f"Control = the better visibility reader of 0b at t3 ({r['control']}, seed-avg). Rules in research/PREREG_stage0.md. Exploratory.", "",
          f"F1: real-pool t1 {F['real_t1']:.2f}, t3 {F['real_t3']:.2f}; shown SFT t1 {F['shown_t1']:.2f}, t3 {F['shown_t3']:.2f}; "
          f"hidden SFT t3 {F['hidden_t3']:.2f}.",
          f"**F0** real-pool t3 − control t3: {f(r['F0_real_t3_minus_control_t3'])} (bar ≥ +{CONTRIB_BAR}, lower bound > 0).",
          f"Real-pool − shown: t1 {f(r['real_t1_minus_shown_t1'])}, t3 {f(r['real_t3_minus_shown_t3'])}. "
          f"Real-pool t3 − t1: {f(r['real_t3_minus_t1'])}; covered at t1 {f(r['real_covered_t3_minus_t1'])}.",
          f"→ **{r['verdict']}**.", ""]
    return {"S0F": r}, md


S20 = "step20_dapo_eval.csv"
S20B = ("step20_dapo_s1_eval.csv", "step20_dapo_s2_eval.csv")   # seeds 1, 2 (separate runs)
GRPO15 = [f"1.5B_grpo_s{k}" for k in (0, 1, 2)]
DAPO = [f"1.5B_dapo_s{k}" for k in (0, 1, 2)]


def s0c(shown, dapo):
    """shown: Step 15 rows (SFT and GRPO seeds 0-2, shown); dapo: Step 20 rows (shown)."""
    readers = [r for r in DAPO if r in set(dapo.reader)]
    out = {"dapo_seeds": readers}
    for t in (1, 3):
        S, Gr = _w(shown, SHOWN, t).mean(1), _w(shown, GRPO15, t).mean(1)
        D = _w(dapo, readers, t).mean(1)
        idx = S.index.intersection(D.index)
        S, Gr, D = S[idx], Gr[idx], D[idx]
        gap = float((S - Gr).mean())
        out[f"t{t}"] = {"n": int(len(idx)), "F1": {"sft": round(float(S.mean()), 2), "grpo": round(float(Gr.mean()), 2),
                                                   "dapo": round(float(D.mean()), 2)},
                        "dapo_minus_grpo": _stat(D - Gr), "sft_minus_dapo": _stat(S - D),
                        "gap_closure_pct": round(100 * float((D - Gr).mean()) / gap, 1) if abs(gap) > 1e-9 else None}
    g, dg = out["t1"]["gap_closure_pct"], out["t1"]["dapo_minus_grpo"]
    if g is not None and g >= 50 and dg["ci95"][0] > 0:
        out["verdict"] = "STARVED by zero-variance groups" + ("" if len(readers) >= 3 else " (seed 0 only: run seeds 1, 2 before a claim)")
    elif g is not None and g < 25:
        out["verdict"] = "SFT beats GRPO STANDS"
    else:
        out["verdict"] = "UNRESOLVED"
    return out


def analyse_c(shown=None, dapo=None):
    if shown is None:
        if not (data.exists(S15) and data.exists(S20)):
            return None, []
        shown, dapo = _read(S15), _read(S20)
        extra = [_read(x) for x in S20B if data.exists(x)]      # seeds 1, 2 (2027-01-02 amendment)
        if extra:
            dapo = pd.concat([dapo, *extra], ignore_index=True)
    shown = shown[shown.view == "shown"] if "view" in shown else shown
    dapo = dapo[dapo.view == "shown"] if "view" in dapo else dapo
    r = s0c(shown, dapo)
    if data.exists("step20_dapo_summary.json"):
        with open(data.path("step20_dapo_summary.json")) as fh:
            js = json.load(fh)
        r["E1"], r["dynamic_sampling"] = js.get("E1"), js.get("dynamic_sampling")
    f = lambda x: f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] (n = {x['n']})"
    md = ["## S0C · Stage 0c: DAPO reader (Step 20), questions 3000-4999", "",
          f"DAPO reader ({', '.join(x.replace('1.5B_', '') for x in r['dapo_seeds'])}) vs Step 15's seed-avg SFT and GRPO readers, "
          "queries shown, same pools. Rules in research/PREREG_stage0.md. Exploratory.", "",
          "| | SFT | GRPO | DAPO | DAPO − GRPO | gap closed |", "|---|---|---|---|---|---|"]
    for t in (1, 3):
        x = r[f"t{t}"]
        md.append(f"| t{t} | {x['F1']['sft']:.2f} | {x['F1']['grpo']:.2f} | {x['F1']['dapo']:.2f} | {f(x['dapo_minus_grpo'])} | "
                  f"{x['gap_closure_pct']}% |")
    if r.get("dynamic_sampling"):
        ds = r["dynamic_sampling"]
        md += ["", f"Dynamic sampling: first-draw informative groups {ds['first_draw_informative_pct']}%, mean prompts drawn per "
                   f"step {ds['mean_prompts_drawn']}, steps with 8 informative groups {ds['steps_full_8']}%."]
    md += ["", f"→ **{r['verdict']}** (rule at t1: ≥ 50% closed with DAPO − GRPO lower bound > 0 = starved; < 25% = SFT beats GRPO stands).", ""]
    return {"S0C": r}, md


S21 = "step21_transfer_eval.csv"


def _col(d, set_, reader, t):
    x = d[(d.set == set_) & (d.reader == reader) & (d.t == t)].set_index(KEY).f1
    return x.astype(float) * 100


def s0e(ev):
    out = {}
    for dsn, d in ev.groupby("dataset"):
        r = {}
        for t in (1, 3):
            sft, grpo = _col(d, "pools_grpo", "1.5B_sft_s0", t), _col(d, "pools_grpo", "1.5B_grpo_s0", t)
            base = _col(d, "pools_base", "1.5B_sft_s0", t)
            r[f"t{t}"] = {"F1": {"sft_on_grpo_pools": round(float(sft.mean()), 2), "grpo_on_grpo_pools": round(float(grpo.mean()), 2),
                                 "sft_on_base_pools": round(float(base.mean()), 2),
                                 "grpo_on_base_pools": round(float(_col(d, "pools_base", "1.5B_grpo_s0", t).mean()), 2)},
                          "grpo_minus_sft_reader": _stat(grpo - sft), "query_gain_sft_reader": _stat(sft - base)}
        rr, qq = r["t1"]["grpo_minus_sft_reader"], r["t1"]["query_gain_sft_reader"]
        flags = []
        if rr["ci95"][0] > 0:
            flags.append("reader ranking REVERSES")
        if qq["ci95"][1] < 0:
            flags.append("query-agent gain REVERSES")
        r["verdict"] = "; ".join(flags) + " → limit that conclusion to HotpotQA" if flags else "HotpotQA rankings hold"
        out[dsn] = r
    return out


def analyse_e(ev=None):
    if ev is None:
        if not data.exists(S21):
            return None, []
        ev = _read(S21)
    r = s0e(ev)
    f = lambda x: f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
    md = ["## S0E · Stage 0e: MuSiQue and 2WikiMultihopQA, zero-shot (Step 21)", "",
          "1,000 dev questions each, 2 blocks of 500 with their own corpora; queries shown. Reader rows: original query "
          "agent's pools; query gain: SFT reader, original − untrained query agent. Rules in research/PREREG_stage0.md.", "",
          "| Dataset | t | SFT | GRPO | GRPO − SFT reader | SFT, untrained-query pools | query gain |", "|---|---|---|---|---|---|---|"]
    for dsn, x in r.items():
        for t in (1, 3):
            y = x[f"t{t}"]
            md.append(f"| {dsn} | {t} | {y['F1']['sft_on_grpo_pools']:.2f} | {y['F1']['grpo_on_grpo_pools']:.2f} | "
                      f"{f(y['grpo_minus_sft_reader'])} | {y['F1']['sft_on_base_pools']:.2f} | {f(y['query_gain_sft_reader'])} |")
    md += [""] + [f"**{dsn}** → {x['verdict']}." for dsn, x in r.items()] + [""]
    return {"S0E": r}, md


S22 = "step22_query_sft_eval.csv"
S22T = "step22_query_sft_traj.csv"
S15T = "step15_confirm_traj.csv"
Q_BAR = 1.0


def s0d(shown, qsft, traj15=None, traj22=None):
    """GRPO query agent (Step 15 pools) vs best-of-8 SFT query agent (Step 22 pools), SFT reader seed 0, shown."""
    out = {}
    for t in (1, 3):
        g = _col(shown, "pools_grpo", "1.5B_sft_s0", t)
        q = _col(qsft, "pools_qsft", "1.5B_sft_s0", t)
        idx = g.index.intersection(q.index)
        out[f"t{t}"] = {"F1": {"grpo_query": round(float(g[idx].mean()), 2), "sft_query": round(float(q[idx].mean()), 2)},
                        "grpo_minus_sft_query": _stat(g[idx] - q[idx])}
    if traj15 is not None and traj22 is not None:
        cov = lambda tr: {int(t): round(100 * float(x.gold_covered.astype(str).str.lower().eq("true").mean()), 2)
                          for t, x in tr.groupby("t")}
        out["coverage_by_t"] = {"grpo_query": cov(traj15[traj15.set == "pools_grpo"] if "set" in traj15 else traj15),
                                "sft_query": cov(traj22)}
    d = out["t1"]["grpo_minus_sft_query"]
    if d["mean"] < Q_BAR:
        out["verdict"] = "DROP the query-agent RL claim (a supervised best-of-8 agent does as well)"
    elif d["ci95"][0] > 0:
        out["verdict"] = "KEEP the query-agent RL claim"
    else:
        out["verdict"] = "UNRESOLVED"
    return out


def analyse_d(shown=None, qsft=None):
    t15 = t22 = None
    if shown is None:
        if not (data.exists(S15) and data.exists(S22)):
            return None, []
        shown, qsft = _read(S15), _read(S22)
        if data.exists(S15T) and data.exists(S22T):
            t15 = pd.read_csv(data.path(S15T), dtype={"id": str}, keep_default_na=False, na_values=[""])
            t22 = pd.read_csv(data.path(S22T), dtype={"id": str}, keep_default_na=False, na_values=[""])
    shown = shown[shown.view == "shown"] if "view" in shown else shown
    r = s0d(shown, qsft, t15, t22)
    if data.exists("step22_query_sft_summary.json"):
        with open(data.path("step22_query_sft_summary.json")) as fh:
            js = json.load(fh)
        r["E1_gold_gain"], r["best_of_8"], r["picked_lr"] = js.get("E1_gold_gain"), js.get("best_of_8"), js["meta"].get("picked_lr")
    f = lambda x: f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] (n = {x['n']})"
    md = ["## S0D · Stage 0d: query agent trained by SFT on its best-of-8 queries (Step 22), questions 3000-4999", "",
          "SFT reader seed 0, queries shown. GRPO query agent = Step 15's pools; SFT query agent = Step 22's pools. "
          "Rules in research/PREREG_stage0.md. Exploratory.", ""]
    for t in (1, 3):
        x = r[f"t{t}"]
        md.append(f"t{t}: GRPO query {x['F1']['grpo_query']:.2f}, SFT query {x['F1']['sft_query']:.2f}; "
                  f"GRPO − SFT {f(x['grpo_minus_sft_query'])}.")
    if r.get("coverage_by_t"):
        md.append("Coverage by t: " + "; ".join(f"{k} " + ", ".join(f"t{t} {v:.1f}" for t, v in c.items()) for k, c in r["coverage_by_t"].items()) + ".")
    md += ["", f"→ **{r['verdict']}** (rule at t1: GRPO − SFT < {Q_BAR} = drop; ≥ {Q_BAR} with lower bound > 0 = keep).", ""]
    return {"S0D": r}, md
