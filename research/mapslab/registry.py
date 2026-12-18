"""New experiments from the review, each gated on the result files it needs.

Every new run writes the same per-step CSV schema as ``results/step6c_*_test_steps.csv``
(one row per question x t, t = 0..3, columns listed in research/PROTOCOL.md). When the
files exist the harness analyses them; when they do not, the report lists what is
missing and the definition of done, so the plan and the evidence live in one place.
"""
from __future__ import annotations

import glob
import os
import re

from . import controllers as C
from . import data, stats

EXPERIMENTS = [
    {"id": "P1", "title": "Reward comparison for the query agent",
     "files": "p1_{arm}_test_steps.csv",
     "arms": ["untrained", "sft", "grpo_title_coverage", "grpo_answer_gain", "grpo_hybrid"],
     "reference": "untrained",
     "done": "All five arms on questions 800-999 with one answer agent held fixed; each arm compared at "
             "the SAME budget (t=1) and over t=0..3, 3 training seeds per GRPO arm.",
     "guards": "Existing reward designs (TRIO's answer-gain reward) explaining the gains."},
    {"id": "P2b", "title": "Evidence use by reader size",
     "files": "p2_reader_{arm}_test_steps.csv",
     "arms": ["1.5B_base", "1.5B_grpo", "3B_base", "3B_grpo", "7B"],
     "reference": "1.5B_base",
     "done": "Same frozen evidence pools (the 1.5B_grpo query agent's) read by each reader at t=0..3.",
     "guards": "Confusing retrieval quality with reasoning quality."},
    {"id": "P4", "title": "Generalisation",
     "files": "p4_{arm}_test_steps.csv",
     "arms": ["hotpotqa_seed{s}", "2wiki_seed{s}", "musique_seed{s}"],
     "reference": None,
     "done": "HotpotQA, 2WikiMultiHopQA and MuSiQue with a corpus of at least 100k passages, 3 seeds each, "
             "untrained vs trained 1.5B and 7B.",
     "guards": "Benchmark-specific improvements."},
]


def _arm_files(exp):
    pat = os.path.join(data.RESULTS, exp["files"].replace("{arm}", "*"))
    rx = re.compile(re.escape(exp["files"]).replace(r"\{arm\}", "(.+)"))
    found = {}
    for f in sorted(glob.glob(pat)):
        m = rx.fullmatch(os.path.basename(f))
        if m:
            found[m.group(1)] = os.path.basename(f)
    return found


def analyse_arms(exp, found):
    arms = {a: data.load_steps(f) for a, f in found.items()}
    common = set.intersection(*(set(d.id) for d in arms.values()))
    arms = {a: d[d.id.isin(common)] for a, d in arms.items()}
    res = {}
    ref = exp.get("reference")
    for a, d in arms.items():
        r = {"by_t_f1": d.groupby("t").f1.mean().mul(100).round(2).to_dict(),
             "by_t_coverage": d.groupby("t").gold_covered.mean().mul(100).round(2).to_dict()}
        if ref in arms and a != ref:
            r["vs_ref_at_t1"] = stats.paired(C.fixed(arms[ref], 1), C.fixed(d, 1))
            r["coverage_vs_ref_at_t1"] = stats.paired(C.fixed(arms[ref], 1), C.fixed(d, 1), col="gold_covered")
        res[a] = r
    return {"n_questions": len(common), "arms": res}


def run_all():
    out, md = {}, ["## New experiments (need new GPU runs)", ""]
    for exp in EXPERIMENTS:
        found = _arm_files(exp)
        if not found:
            out[exp["id"]] = {"status": "no data yet", "expects": exp["files"]}
            md += [f"**{exp['id']} · {exp['title']}**: no result files yet. Expects "
                   f"`results/{exp['files']}` for arms {', '.join(exp['arms'])}.",
                   f"Done when: {exp['done']} Guards against: {exp['guards']}", ""]
            continue
        r = analyse_arms(exp, found)
        missing = [a for a in exp["arms"] if "{s}" not in a and a not in found]
        out[exp["id"]] = {"status": "partial" if missing else "complete", "missing_arms": missing, **r}
        md += [f"**{exp['id']} · {exp['title']}** ({out[exp['id']]['status']}, n = {r['n_questions']})", "",
               "| Arm | F1 t=0 | t=1 | t=2 | t=3 | Coverage t=1 | F1 vs reference at t=1 |", "|---|---|---|---|---|---|---|"]
        for a, v in r["arms"].items():
            f = v["by_t_f1"]
            ci = v.get("vs_ref_at_t1")
            cis = f"{ci['mean']:+.2f} [{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}]" if ci else "—"
            md.append(f"| {a} | " + " | ".join(f"{f.get(t, float('nan')):.2f}" for t in (0, 1, 2, 3)) +
                      f" | {v['by_t_coverage'].get(1, float('nan')):.1f} | {cis} |")
        md.append("")
    return out, md
