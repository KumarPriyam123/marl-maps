# Closeout pre-registration, steps 4 and 5: query-reader compatibility and the adaptive system

Written 2026-12-27, before Steps 16 and 17 run. No trajectory beyond t = 1 exists for query seeds 1 and 2, no SFT
reader has read their pools, and no judge output, stop decision or t0/t2 answer exists for questions 3000-4999.
Committed to `main` before the runs; the commit hash of this file is the time stamp. Rules come from the
2026-12-24 panel (`research/runs/research-2026-12-24T15-44-10-458Z-lxIy4y/report.md`, steps 4 and 5) and its
reviewers' notes (a fixed-t1 comparison for step 5). Analysis code: `research/mapslab/qcompat.py` (A9) and
`research/mapslab/adaptive.py` (A10), committed with this file. Any later change is listed under "Deviations".
Statistics everywhere: paired bootstrap over questions stratified by block, 10,000 resamples, seed 0.

## Step 16 (closeout step 4): query-reader compatibility

Data: HotpotQA questions 1000-2999 (the Step 8 blocks and corpora). These questions chose the recommended
configuration, so this is a robustness check, not a confirmation.
- Pools: one trajectory per question to t = 3 from each new query-agent seed (`adapters/step12_qseed1`, `_qseed2`),
  Step 8 orchestration. The t = 1 part must reproduce Step 12 (>= 98% identical queries, coverage within 0.5).
- Reader: the original SFT reader (`adapters/step11_sft`), queries shown, t = 1 and t = 3.
- Baseline: the same reader on the untrained query agent's pools (Step 11, `pools_base`). Seed 0 = Step 11
  `pools_grpo`. The GRPO reader at t1 on the seed pools comes from Step 12.

Contrasts, for each query seed k in {0, 1, 2}:
- Q1, query gain with the SFT reader: F1(SFT on seed-k pools) − F1(SFT on untrained-query pools), at t1 and t3.
- Q2, SFT − GRPO reader at t1 on seed-k pools.
- Q3, SFT t3 − t1 on seed-k pools (all questions, and questions covered at t1), with the C2 wording of
  `PREREG_closeout.md` (gain if 95% lower bound > +1 and both blocks positive; negligible if the 90% interval is
  inside ±1; else unresolved). Descriptive.

Verdict (over the new seeds 1 and 2):
- REVERSAL if for either new seed Q1 at t1 or at t3, or Q2 at t1, has a 95% upper bound < 0. The recommendation
  (GRPO query agent + SFT reader) is then limited to the tested checkpoints.
- COMPATIBLE if for both new seeds Q1 at t1 has mean >= +2 F1 with 95% lower bound > 0, and Q2 at t1 has mean > 0.
- Otherwise WEAK (no reversal, but the bars are not met).

## Step 17 (closeout step 5): the adaptive system

Data: questions 3000-4999 (each block with its own corpus). Step 15 already read the t1 and t3 pools of these
questions with the SFT reader, so the fixed-t1 and fixed-t3 scores are known (seed 0: 57.10 and 58.61). The stop
policy and the judge are frozen here, before any judge output or stop decision on these questions exists.

Pipeline: original query agent (seed 0), original SFT reader (seed 0), queries shown; judge = untrained
Qwen2.5-1.5B-Instruct with the Step 6c prompt; confidence = P(Sufficient) from the first verdict token.
Frozen policy: `results/step17_legacy3_policy.json`, the "logreg, 3 features" controller of section P3
(features t, judge confidence logit, new passages in the last search; lambda 0.05; fit on the GRPO-reader
pipeline's questions 400-799; theta 0.80). It reproduces P3's held-out row (56.39 F1, 151 searches on 200
questions). Stop at the first t with P(stop) >= theta, always at t = 3; the judge is not called at t = 3.

Systems: fixed t1; fixed t3; adaptive; matched random (the adaptive run's multiset of extra-search counts dealt to
questions at random, expected F1 over 200 deals, seed 0). Reference only: judge-stop (first t the judge says
"Sufficient").

Measures: F1, EM, mean extra searches, LLM calls, tokens (prompt + completion of every query, judge and reader
call). Latency, primary: live wall-clock seconds per question, batch size 1, on the first 100 questions of each
block (200), each system run end to end from the question with nothing reused between systems, in rotating order;
secondary: amortised GPU seconds from the batched run on all 2,000.

Adoption: the adaptive system is adopted only if all hold:
- D1, F1(adaptive) − F1(fixed t3): mean >= −0.5;
- D2, the same: 95% lower bound > −1;
- D3, mean extra searches <= 2.1 (at least 30% fewer than fixed t3);
- D4, live latency: mean paired difference adaptive − fixed t3 < 0 (95% interval reported);
- D5, F1(adaptive) − F1(matched random): 95% lower bound > 0.
Otherwise the legacy policy is retired for the SFT pipeline. F1(adaptive) − F1(fixed t1) is reported with its
interval; if adaptive is not adopted and does not beat fixed t1 (95% lower bound > 0), fixed t1 stays the cheaper
recommended setting. A new controller is not tuned on these questions.

## Validity checks (must pass, else the run is repeated, not analysed)
Step 16: every question has 4 steps per seed; every item read; empty answers < 5%; no prompt truncated; Step 12
t1 reproduced; questions 1000-2999 only. Step 17: every question has 4 steps; judge parseable >= 90% and
confidence captured >= 80%; empty answers < 5%; no prompt truncated; Step 15 queries reproduced (>= 98%) and, in
the full run, Step 15 SFT seed-0 answers at t1/t3 reproduced (>= 98%); live runs complete; live adaptive stop
decisions match the batched ones on >= 90% of the timed questions; questions 3000-4999 only.

## Deviations
None yet.
