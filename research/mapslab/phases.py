"""The analyses. Each returns (result dict, markdown section).

Phases follow the external review (see research/topics/astra-review.md):
  P0 claims audit       existing data   which headline claims hold, in defensible wording
  P1 reward comparison  NEW RUNS        title-coverage vs answer-gain vs SFT vs untrained
  P2 evidence use       existing data   coverage keeps rising after 1 search, F1 does not
  P3 controller         existing data   is the 9-feature SGWM policy needed?
  P4 generalisation     NEW RUNS        2Wiki / MuSiQue, larger corpus, seeds
  P5 efficiency         partly existing real tokens / latency instead of calls x params
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import controllers as C
from . import data, stats


def _fmt_ci(r):
    return f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"


# --- P0 ---------------------------------------------------------------------------------

def p0_claims(pipes):
    te = {k: p.test for k, p in pipes.items()}
    pk = {"1.5B_base": {}, "1.5B_grpo": {}, "7B": {}}
    for k in ("1.5B_base", "1.5B_grpo"):
        pk[k]["learned"], _ = C.logreg(pipes[k].train, te[k], data.CHEAP)
    pk["7B"]["learned"], _ = C.frozen_7b(te["7B"])
    for k in pk:
        pk[k]["fixed1"] = C.fixed(te[k], 1)
        pk[k]["judge"] = C.judge_stop(te[k])
        pk[k]["full"] = C.fixed(te[k], int(te[k].t.max()))
    sc = {k: {n: C.score(v, pipes[k].params_b) for n, v in d.items()} for k, d in pk.items()}

    out = {
        "grpo_vs_base_at_fixed1": stats.paired(pk["1.5B_base"]["fixed1"], pk["1.5B_grpo"]["fixed1"]),
        "grpo_vs_base_learned": stats.paired(pk["1.5B_base"]["learned"], pk["1.5B_grpo"]["learned"]),
        "grpo_vs_7B_learned": stats.paired(pk["7B"]["learned"], pk["1.5B_grpo"]["learned"]),
        "grpo_vs_7B_equivalence": {m: stats.tost(pk["7B"]["learned"], pk["1.5B_grpo"]["learned"], m)
                                   for m in (2.0, 5.0)},
    }
    s7 = sc["7B"]
    extra_l, extra_j = s7["learned"]["avg_extra_retrievals"], s7["judge"]["avg_extra_retrievals"]
    out["7B_learned_vs_judge_searches"] = {
        "fewer_extra_searches_pct": round(100 * (1 - extra_l / extra_j), 1),
        "fewer_total_retrievals_pct": round(100 * (1 - (1 + extra_l) / (1 + extra_j)), 1)}
    out["compute_ratio_7B_over_grpo"] = round(
        s7["learned"]["llm_calls_x_params_B"] / sc["1.5B_grpo"]["learned"]["llm_calls_x_params_B"], 2)
    out["scores"] = sc

    e = out["grpo_vs_7B_equivalence"]
    md = ["## P0 · Claims audit (existing data)", "",
          "| Claim | What the saved data support |", "|---|---|",
          f"| GRPO helps the 1.5B pipeline | +{out['grpo_vs_base_at_fixed1']['mean']:.2f} F1 at the same budget "
          f"(exactly one extra search), 95% CI [{out['grpo_vs_base_at_fixed1']['ci95'][0]:+.2f}, "
          f"{out['grpo_vs_base_at_fixed1']['ci95'][1]:+.2f}]. With each system's own stop policy: "
          f"{_fmt_ci(out['grpo_vs_base_learned'])}, but budgets differ there. |",
          f"| 1.5B matches 7B | Difference {_fmt_ci(out['grpo_vs_7B_learned'])}. Equivalence within ±2 F1: "
          f"{'shown' if e[2.0]['equivalent'] else 'not shown'}; within ±5: "
          f"{'shown' if e[5.0]['equivalent'] else 'not shown'} (90% CI {e[5.0]['ci90']}). "
          f"Smallest margin the data can show: ±{e[5.0]['smallest_margin_shown']}. |",
          f"| 32% fewer retrievals | {out['7B_learned_vs_judge_searches']['fewer_extra_searches_pct']}% fewer "
          f"*extra* searches, {out['7B_learned_vs_judge_searches']['fewer_total_retrievals_pct']}% fewer total "
          f"retrievals (7B, learned vs judge-stop). |",
          f"| 5x less compute | {out['compute_ratio_7B_over_grpo']}x lower calls x parameters (a proxy, see P5). |",
          ""]
    # keys with float margins are awkward in JSON
    out["grpo_vs_7B_equivalence"] = {str(k): v for k, v in e.items()}
    return out, md, pk


# --- P2 ---------------------------------------------------------------------------------

def p2_evidence(pipes):
    out, md = {}, ["## P2 · Evidence utilisation (existing data)", "",
                   "Coverage = all supporting titles in the pool. Per pipeline, by number of extra searches t.", ""]
    for k, p in pipes.items():
        d = p.test
        by_t = d.groupby("t").agg(coverage=("gold_covered", "mean"), f1=("f1", "mean"),
                                  answer_changed=("pred_changed", "mean")).mul(100).round(2)
        wide = d.pivot(index="id", columns="t", values="f1")
        cov1 = d[(d.t == 1) & (d.gold_covered == 1)].id
        w = wide.loc[wide.index.isin(cov1)]
        last = int(d.t.max())
        delta = w[last] - w[1]
        trans = {"n_covered_after_1": int(len(w)),
                 "worse_by_t_max": int((delta < -1e-9).sum()), "better_by_t_max": int((delta > 1e-9).sum()),
                 "mean_f1_change_pts": round(100 * delta.mean(), 2)}
        # F1 split by coverage: is evidence there but not used?
        split = d.groupby(["t", "gold_covered"]).f1.mean().mul(100).round(2).unstack().rename(
            columns={0.0: "f1_not_covered", 1.0: "f1_covered"})
        out[k] = {"by_t": by_t.reset_index().to_dict("records"), "covered_after_1": trans,
                  "f1_by_coverage": split.reset_index().to_dict("records")}
        md += [f"**{k}**", "", "| t | coverage % | F1 | F1 when covered | F1 when not | answer changed % |",
               "|---|---|---|---|---|---|"]
        for t, r in by_t.iterrows():
            s = split.loc[t]
            md.append(f"| {int(t)} | {r.coverage:.1f} | {r.f1:.2f} | {s.get('f1_covered', np.nan):.2f} | "
                      f"{s.get('f1_not_covered', np.nan):.2f} | {r.answer_changed:.1f} |")
        md += ["", f"Of {trans['n_covered_after_1']} questions fully covered after one search, "
                   f"{trans['worse_by_t_max']} got worse and {trans['better_by_t_max']} better by t={last} "
                   f"(mean {trans['mean_f1_change_pts']:+.2f} F1).", ""]
    return out, md


# --- P3 ---------------------------------------------------------------------------------

def p3_controller(pipes, learned_picks):
    out, md = {}, ["## P3 · Controller ablation (existing data)", "",
                   "Matched-budget controllers hand out exactly the learned policy's search counts.", ""]
    for k, p in pipes.items():
        te, tr = p.test, p.train
        learned = learned_picks[k]["learned"]
        budget = learned.t.values
        rows = {
            "random, matched budget": C.random_matched(te, budget),
            "judge confidence, matched budget": C.confidence_ranked(te, budget),
            "best fixed budget (chosen on train)": C.learned_fixed_budget(tr, te)[0],
            "logreg, 3 features": C.logreg(tr, te, C.THREE)[0],
            "logreg, 9 features (trained here)": C.logreg(tr, te, data.CHEAP)[0],
            "value regression (Stop-RAG style)": C.value_regression(tr, te)[0],
            "reported learned policy": learned,
            "judge stop": C.judge_stop(te),
            "always 1 extra search": C.fixed(te, 1),
            "oracle (upper bound)": C.oracle(te),
        }
        res = {}
        for name, pk in rows.items():
            res[name] = {"F1": round(100 * pk.f1.mean(), 2), "EM": round(100 * pk.em.mean(), 2),
                         "total_extra_searches": int(round(pk.t.sum())),
                         "vs_learned_f1": stats.paired(learned, pk)}
        out[k] = res
        md += [f"**{k}** (n = {te.id.nunique()})", "",
               "| Controller | F1 | EM | Extra searches | F1 vs reported policy (95% CI) |", "|---|---|---|---|---|"]
        for name, r in res.items():
            ci = "—" if name == "reported learned policy" else _fmt_ci(r["vs_learned_f1"])
            md.append(f"| {name} | {r['F1']:.2f} | {r['EM']:.1f} | {r['total_extra_searches']} | {ci} |")
        md.append("")
    return out, md


# --- P5 ---------------------------------------------------------------------------------

def p5_efficiency(pipes):
    out, md = {}, ["## P5 · Efficiency (partly existing data)", ""]
    s5 = pd.read_csv(data.path("step5_n200_steps.csv"))
    if "step_latency_s" in s5:
        lat = s5.groupby("t").step_latency_s.mean().round(3)
        out["7B_mean_step_latency_s_by_t"] = {int(k): float(v) for k, v in lat.items()}
        md.append("7B wall-clock per step (Kaggle T4, from `step5_n200_steps.csv`): " +
                  ", ".join(f"t={int(k)}: {v:.2f}s" for k, v in lat.items()) + ".")
    have = [c for c in ("prompt_tokens", "completion_tokens", "latency_s", "gpu_s")
            if all(c in p.test for p in pipes.values())]
    out["measured_columns_available"] = have
    md += ["", "The 1.5B logs carry no tokens or latency, so the 1.5B vs 7B compute claim is still the "
               "calls x parameters proxy. To close P5, log `prompt_tokens`, `completion_tokens`, `latency_s` "
               "per step on one serving stack (see PROTOCOL.md); this section then fills itself in." if not have
           else f"Measured columns found: {have}.", ""]
    return out, md
