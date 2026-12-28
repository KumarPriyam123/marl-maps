"""Stage 0a of the 2026-12-28 panel: zero-GPU checks on saved data (section S0A).

Inputs: results/step15_confirm_eval.csv (6 trained readers + untrained, t1/t3, questions 3000-4999),
results/step17_adaptive_steps.csv (SFT seed 0 at every t = 0..3 on the same questions), the reader GRPO train logs.

1. Answer form: words per answer, EM vs F1, how often SFT and GRPO (seed 0) disagree, and who wins the flips.
2. SFT t1 -> t3 answer flips by coverage at t1 (better / worse / same, EM and F1).
3. Oracle cost frontier (panel rule 0a): starting from t1, give extra searches only where they raise F1 most
   (gold-answer oracle, so an upper bound for any stop policy) until the mean reaches 1.8 searches; if even this
   falls more than 0.5 F1 below fixed t3, adaptive stopping is dead.
4. Reader GRPO groups with zero reward variance (from the train logs). The split into all-correct and all-wrong
   groups is not logged; it needs a rollout re-run.
5. Writes the blind audit sheet (50 SFT-vs-GRPO disagreements + 50 SFT t1->t3 flips) to research/labels/.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import data
from .confirm import _boot, _ci

S15, S17 = "step15_confirm_eval.csv", "step17_adaptive_steps.csv"
KEY = ["block", "id"]
SFT0, GRPO0 = "1.5B_sft_s0", "1.5B_grpo_s0"
LABELS = os.path.join(data.ROOT, "research", "labels")
BUDGET = 1.8


def _read(name):
    d = pd.read_csv(data.path(name), keep_default_na=False, na_values=[""], dtype={"id": str})
    d["gold_covered"] = d.gold_covered.astype(str).str.lower().eq("true")
    return d


def answer_form(e):
    out = {}
    for t in (1, 3):
        x = e[e.t == t]
        out[f"t{t}"] = {r: {"words": round(float(g.pred_words.mean()), 2), "F1": round(100 * float(g.f1.mean()), 2),
                            "EM": round(100 * float(g.em.mean()), 2),
                            "F1_minus_EM": round(100 * float((g.f1 - g.em).mean()), 2)}
                        for r, g in x.groupby("reader")}
        w = x.pivot_table(index=KEY, columns="reader", values=["pred", "f1"], aggfunc="first")
        diff = w["pred"][SFT0] != w["pred"][GRPO0]
        d = (w["f1"][SFT0] - w["f1"][GRPO0])[diff]
        out[f"t{t}"]["sft0_vs_grpo0"] = {"n_questions": int(len(w)), "answers_differ_pct": round(100 * float(diff.mean()), 2),
                                         "sft_better": int((d > 0).sum()), "grpo_better": int((d < 0).sum()),
                                         "same_f1": int((d == 0).sum())}
    return out


def flips(e, reader=SFT0):
    x = e[e.reader == reader].pivot_table(index=KEY, columns="t", values=["f1", "em", "gold_covered"], aggfunc="first")
    ch = x["f1"][3] - x["f1"][1]
    cov = x["gold_covered"][1].astype(bool)
    res = {}
    for name, m in (("all", slice(None)), ("covered_at_t1", cov.values), ("incomplete_at_t1", ~cov.values)):
        c, em1, em3 = ch[m], x["em"][1][m], x["em"][3][m]
        res[name] = {"n": int(len(c)), "f1_better": int((c > 0).sum()), "f1_worse": int((c < 0).sum()),
                     "em_right_to_wrong": int(((em1 == 1) & (em3 == 0)).sum()),
                     "em_wrong_to_right": int(((em1 == 0) & (em3 == 1)).sum()),
                     "mean_change_f1": round(100 * float(c.mean()), 2)}
    return res


def oracle_frontier(s, budget=BUDGET):
    """Greedy oracle allocation over t in {1, 2, 3}: each question starts at t1; upgrades (to the question's best
    later t) are taken in order of F1 gain per extra search until the mean search count reaches ``budget``."""
    w = s.pivot_table(index=KEY, columns="t", values="f1", aggfunc="first") * 100
    n = len(w)
    best_t = w[[2, 3]].idxmax(axis=1)
    gain = w[[2, 3]].max(axis=1) - w[1]
    cost = best_t - 1
    order = (gain / cost).sort_values(ascending=False, kind="mergesort").index
    t = pd.Series(1, index=w.index)
    spare = budget * n - n
    for q in order:
        if gain[q] <= 0 or cost[q] > spare:
            continue
        t[q] = best_t[q]
        spare -= cost[q]
    f1 = pd.Series([w.at[q, t[q]] for q in w.index], index=w.index)
    blocks = w.index.get_level_values("block").values
    bo = _boot((f1 - w[3]).values, blocks)
    res = {"budget_mean_searches": budget, "mean_searches": round(float(t.mean()), 3),
           "F1_oracle_frontier": round(float(f1.mean()), 2), "F1_fixed_t1": round(float(w[1].mean()), 2),
           "F1_fixed_t3": round(float(w[3].mean()), 2), "F1_best_any_t_upper_bound": round(float(w.max(axis=1).mean()), 2),
           "frontier_minus_t3": {"mean": round(float((f1 - w[3]).mean()), 2), "ci95": _ci(bo)}}
    res["stopping_dead"] = bool(res["frontier_minus_t3"]["mean"] < -0.5)
    return res


def zero_variance():
    out = {}
    for name, tag in (("step6a_train_log.csv", "grpo_s0"), ("step14_grpo_train_log.csv", "grpo_s1_s2")):
        if not data.exists(name):
            continue
        lg = pd.read_csv(data.path(name))
        groups = 8                                    # 8 prompts per step, one group each
        by = lg.groupby("seed") if "seed" in lg else [(0, lg)]
        for sd, g in by:
            out[f"{tag}_seed{sd}"] = {"steps": int(len(g)),
                                      "informative_group_pct": round(100 * float(g.live_groups.sum()) / (groups * len(g)), 2)}
    return out


def audit_sheet(e, n_each=50, seed=0):
    """Blind sheet: 50 questions where SFT and GRPO (seed 0) disagree at t1, 50 where SFT changes its answer t1 -> t3.
    One row per answer; the key file says which system wrote it."""
    rng = np.random.default_rng(seed)
    x1 = e[e.t == 1].pivot_table(index=KEY, columns="reader", values="pred", aggfunc="first")
    dis = x1.index[(x1[SFT0] != x1[GRPO0]).values]
    xs = e[e.reader == SFT0].pivot_table(index=KEY, columns="t", values="pred", aggfunc="first")
    fl = xs.index[(xs[1] != xs[3]).values]
    pick_d = [dis[i] for i in rng.choice(len(dis), n_each, replace=False)]
    rest = [q for q in fl if q not in set(pick_d)]
    pick_f = [rest[i] for i in rng.choice(len(rest), n_each, replace=False)]
    q = e.drop_duplicates(KEY).set_index(KEY)
    rows = []
    for k, src in [(k, ("sft_vs_grpo_t1", (SFT0, 1), (GRPO0, 1))) for k in pick_d] + \
                  [(k, ("sft_t1_vs_t3", (SFT0, 1), (SFT0, 3))) for k in pick_f]:
        for reader, t in src[1:]:
            p = e[(e.block == k[0]) & (e.id == k[1]) & (e.reader == reader) & (e.t == t)].iloc[0]
            rows.append({"set": src[0], "block": k[0], "id": k[1], "system": f"{reader}@t{t}",
                         "gold": q.loc[k, "gold"], "answer": p.pred})
    d = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    d["item"] = [f"s{i:04d}" for i in range(len(d))]
    return d


def analyse(e=None, s=None, write_sheet=None):
    if e is None:
        if not (data.exists(S15) and data.exists(S17)):
            return None, []
        e, s = _read(S15), _read(S17)
    e = e[e.view == "shown"] if "view" in e else e
    out = {"answer_form": answer_form(e), "sft_flips_t1_to_t3": flips(e), "oracle_frontier": oracle_frontier(s),
           "reader_grpo_informative_groups": zero_variance(),
           "not_possible_from_logs": "split of zero-variance groups into all-correct / all-wrong (needs a rollout re-run)"}
    if write_sheet is None:                    # write once; never overwrite a sheet that may hold labels
        write_sheet = not os.path.exists(os.path.join(LABELS, "stage0a_audit_sheet.csv"))
    if write_sheet:
        sheet = audit_sheet(e)
        os.makedirs(LABELS, exist_ok=True)
        sheet.assign(question="", correct="")[["item", "question", "gold", "answer", "correct"]].to_csv(
            os.path.join(LABELS, "stage0a_audit_sheet.csv"), index=False)
        sheet[["item", "set", "block", "id", "system"]].to_csv(os.path.join(LABELS, "stage0a_audit_key.csv"), index=False)
    out["audit_sheet"] = "research/labels/stage0a_audit_sheet.csv (100 questions, 200 answers; key in stage0a_audit_key.csv)"

    af, fr, fl = out["answer_form"], out["oracle_frontier"], out["sft_flips_t1_to_t3"]
    md = ["## S0A · Stage 0a zero-GPU checks (2026-12-28 panel), questions 3000-4999", "",
          "| Reader (t1) | Words | F1 | EM | F1 − EM |", "|---|---|---|---|---|"]
    for r, v in af["t1"].items():
        if r.startswith("1.5B"):
            md.append(f"| {r.replace('1.5B_', '')} | {v['words']:.2f} | {v['F1']:.2f} | {v['EM']:.2f} | {v['F1_minus_EM']:.2f} |")
    sg = af["t1"]["sft0_vs_grpo0"]
    md += ["", f"SFT s0 and GRPO s0 give different answers on {sg['answers_differ_pct']:.1f}% of questions at t1 "
               f"(SFT better {sg['sft_better']}, GRPO better {sg['grpo_better']}, same F1 {sg['same_f1']}).",
           "SFT s0 t1 → t3: " + "; ".join(f"{k} (n = {v['n']}): F1 better {v['f1_better']}, worse {v['f1_worse']}, EM right→wrong "
                                          f"{v['em_right_to_wrong']}, wrong→right {v['em_wrong_to_right']}, mean {v['mean_change_f1']:+.2f}"
                                          for k, v in fl.items()) + ".",
           f"Oracle cost frontier (SFT s0, gold-answer oracle, ≤ {fr['budget_mean_searches']} searches): {fr['F1_oracle_frontier']:.2f} F1 at "
           f"{fr['mean_searches']:.2f} searches vs fixed t3 {fr['F1_fixed_t3']:.2f} ({fr['frontier_minus_t3']['mean']:+.2f} "
           f"[{fr['frontier_minus_t3']['ci95'][0]:+.2f}, {fr['frontier_minus_t3']['ci95'][1]:+.2f}]); best answer at any t "
           f"{fr['F1_best_any_t_upper_bound']:.2f} → stopping {'DEAD' if fr['stopping_dead'] else 'still has room'}.",
           "Reader GRPO informative groups: " + ", ".join(f"{k} {v['informative_group_pct']:.1f}%" for k, v in out["reader_grpo_informative_groups"].items())
           + f"; {out['not_possible_from_logs']}.", ""]
    return out, md
