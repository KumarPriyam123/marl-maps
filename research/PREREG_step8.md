# Step 8 pre-registration: does hiding the query text help the reader on fresh questions?

Written 2026-12-20, before any Step 8 data exist. Committed to `main` before the full run; the commit
hash of this file is the time stamp. The analysis code is `research/mapslab/step8.py` (section P8 of
`python -m research.mapslab.run`), also committed before the run. Any change after the run is listed
under "Deviations" at the end, with its reason.

## Background (pilot, Step 7, questions 800-999)
On the trained query agent's pools, among the 133 questions whose supporting paragraphs were all in
the pool after one extra search, the trained 1.5B reader's F1 change from t = 1 to t = 3 was −6.95 with
the query lines shown and +1.21 with them hidden: effect of hiding +8.16 [+0.83, +15.90]. Untrained
reader: +0.63 [−5.73, +7.08]. Those questions were reused across Steps 4-7, so this is a hypothesis,
not a finding.

## Data
- HotpotQA distractor validation questions **1000-2999**, never used in any earlier step (Steps 1-7 used
  0-999; the LoRAs were trained on the HotpotQA *train* split). Two blocks of 1,000 (1000-1999,
  2000-2999); each block gets its own corpus built from its own 1,000 questions' paragraphs, exactly as
  the original corpus was built from questions 0-999. Same embedder (all-MiniLM-L6-v2), FAISS, top-3.
- Pools: trajectories from two query agents, run to t = 3 with the Step 6c orchestration (duplicate
  guard, unseen-only retrieval): the Step 6b GRPO query LoRA (`pools_grpo`) and the untrained 1.5B
  (`pools_base`). Queries are generated from the normal pool view (queries shown), as in Step 6c.
- Readers: untrained Qwen2.5-1.5B-Instruct and + Step 6a answer LoRA. Greedy, max 24 new tokens, the
  pipeline's answer prompt.
- Views: `shown` (the Step 6c prompt) and `hidden` (same prompt with every "Query i: ..." line removed;
  passages, titles and order unchanged).
- Each reader reads every pool at t = 1 and t = 3, in both views.

## Covered set
C = questions whose supporting titles are all in the `pools_grpo` pool at t = 1 (pool-source specific for
`pools_base`). Hiding queries does not change pools, so C is the same for both views and both readers.
Expected size about 1,330 of 2,000 (pilot share 66.5%).

## Statistic
For a reader r and pool source s, per question i:
Q(i) = [F1_hidden(t3) − F1_hidden(t1)] − [F1_shown(t3) − F1_shown(t1)], F1 in points (0-100).
Mean over C, 95% percentile paired bootstrap over questions, 10,000 resamples, seed 0 (the harness's
`stats.boot_means`).

## Primary hypothesis (H1)
Trained reader, `pools_grpo`, covered set C: mean Q > 0.
- **Confirmed** if the 95% CI lower bound > 0 **and** the mean ≥ 3.0 F1.
- **Refuted** (no meaningful effect) if the 95% CI upper bound < 3.0.
- Otherwise **inconclusive**.
Power (from the pilot's per-question SD of Q, 45.07 F1, n ≈ 1,330): 0.90 if the true effect is 4 F1,
0.68 if it is 3 F1, ~1.0 at the pilot's 8.16. CI half-width ≈ 2.4 F1.

## Pre-specified secondary analyses (reported with CIs; no claim of significance beyond H1)
- S1 replication of the Step 7 harm: `pools_grpo`, view `shown`, C: trained Δ(t1→t3) − untrained Δ(t1→t3).
- S2 untrained reader, Q on `pools_grpo`, C.
- S3 reader specificity: Q(trained) − Q(untrained) on `pools_grpo`, C.
- S4 query-agent specificity: Q for both readers on `pools_base`, its own covered set.
- S5 where the effect sits: hidden − shown F1 at t = 1 and at t = 3 separately (trained, `pools_grpo`, C);
  the pilot split it roughly half and half (−4.04 at t1, +4.13 at t3).
- S6 all questions (no coverage filter): hidden − shown F1 at t = 3, each reader × pool source.
- S7 the two blocks separately for H1 (direction should agree; no test).

## Exclusions and checks
The run is valid only if the script's checks pass: every question has 4 steps for both query agents,
both readers read every item, < 5% empty answers, readers differ, shown and hidden prompts differ,
no prompt ≥ 32k tokens, block start ≥ 1000. No questions are dropped after the run.

## What we will say
- H1 confirmed → "hiding the query agent's text from a small reader removes the loss from extra
  searches" is a supported claim on fresh questions; S3/S4 say whether it is specific to the trained
  reader or query agent.
- H1 refuted → the pilot effect was noise or specific to questions 800-999; we drop the claim.
- Inconclusive → we report the estimate and CI and do not claim it.

## Deviations
(none yet)
