# Stage 0 pre-registration: the checks before any new method (0b-0f)

Written 2026-12-29, before any Stage 0 GPU run. No reader trained with query lines hidden, no DAPO reader, no query
SFT agent, no MuSiQue/2WikiMultihopQA run and no real-pool SFT reader exists. Committed to `main` before the runs;
the commit hash of this file is the time stamp. The plan comes from the 2026-12-28 panel
(`research/runs/research-2026-12-28T18-20-25-237Z-CexDhL/report.md`, "Stage 0") and the follow-up debate
(`research/runs/research-2026-12-28T22-31-35-418Z-kBbvMV`). Stage 0a (zero GPU) is done: `research/mapslab/stage0a.py`.
Kumar approved the GPU part on 2026-12-29.

Statistics everywhere: paired bootstrap over questions stratified by block, 10,000 resamples, seed 0
(`confirm._boot`). F1 and EM in points (0-100). "Seed-avg" = the mean over a reader's seeds per question.
Each run is checked (its script's PASS lines) before its numbers are read. Design details that are not fixed here
are fixed in a dated amendment below **before** that run's data exists; any later change goes under "Deviations".

**Data reuse.** Questions 3000-4999 were the closeout confirmation set (Steps 15 and 17); 0b, 0c, 0d and 0f read them
again, so their results are exploratory, not confirmations. Questions 5000-6999 stay untouched for the final
confirmation of whatever Stage 0 adopts. Insights-paper results freeze about 2027-01-25.

**Compute.** Kaggle T4 (one GPU used). If Kaggle's weekly GPU quota runs out, the same script runs on Colab (GPU
runtime); outputs then come from the Colab working folder. Where a run is moved, it is noted under "Deviations".

## 0b — Step 18: SFT reader trained with query lines hidden

Script `kaggle/step18_hidden_sft_kaggle.py`; analysis `research/mapslab/stage0.py`, section S0B.

- Training: the Step 11/14 SFT reader recipe (lr 1e-4, 250 steps x 8 prompts, LoRA r16/a32 on q,k,v,o, the same
  TRAIN questions, batches and 3/6/9-passage pools), seeds 0, 1, 2, each from a fresh LoRA (`reinit(seed)`), with one
  change: the training prompt shows passages only (no "Query i:" lines). E1 is read hidden too.
- Evaluation: Step 15's pools rebuilt on questions 3000-4999 (original query agent, seed 0; validity: >= 98% of
  queries identical to Step 15's), read at t = 1 and t = 3 by the three hidden-trained readers, query lines hidden.
- Comparison ("shown"): Step 15's SFT seeds 0-2, trained and read with query lines shown, same pools.

Contrasts (seed-avg hidden H vs seed-avg shown S):
- B1 (primary): H(t3) − S(t3), all questions.
- B2: on questions covered at t1, H(t3) − S(t1) (does hiding remove the covered-question loss from extra searches?).
- B3: on questions not covered at t1, H(t3) − S(t3) (does hiding cost the questions that need more searches?).
- Descriptive: H(t1) − S(t1); H t3 − t1 (all; covered at t1), with the C2 wording of `PREREG_closeout.md`; each seed
  pair; answer length.

Verdict:
- ADOPT hiding if B1 has 95% lower bound > 0, B2 mean >= −0.5 and B3 mean >= −0.5.
- REJECT if B1 has 95% upper bound < 0.
- Otherwise NOT ADOPTED (shown stays the configuration; the result is reported as it is).
If ADOPT, 0f uses the hidden view; otherwise the shown view.

## 0c — DAPO reader GRPO

Does GRPO lose to SFT because most groups carry no signal (S0A: only 22-23% of GRPO groups were informative)?
- A reader trained like Step 6a (same questions, pools, LoRA, 250 steps x 8 prompts, G 4, reward F1 + 0.5 EM, lr
  3e-5) with the DAPO changes of Yu et al. 2025 (arXiv 2503.14476): dynamic sampling (groups whose rewards are all
  equal are dropped and refilled until 8 informative groups make the batch, at most 4 refills), asymmetric clipping
  (epsilon low 0.2, high 0.28), token-level loss averaging, no KL term. The amendment fixes the remaining details.
- Read: queries shown, Step 15 pools on 3000-4999, t = 1 and t = 3. Seed 0 first.
- Gap closure G = [D(t1) − GRPO(t1)] / [SFT(t1) − GRPO(t1)], with the seed-avg Step 15 GRPO and SFT readers.
- G >= 50% (and D − GRPO with 95% lower bound > 0): "GRPO was starved by zero-variance groups"; run seeds 1 and 2
  before this enters the paper. G < 25%: "SFT beats GRPO" stands. Otherwise unresolved.

## 0d — query agent trained by SFT on its best-of-8 queries

Is the GRPO query agent's gain specific to RL?
- From the untrained query agent, sample 8 queries per state at temperature 1 on the Step 6b training questions,
  keep the one with the highest Step 6b coverage reward (ties: the first), and LoRA-SFT the query agent on those
  (matched to Step 6b in questions, LoRA and steps; lr picked on held-out coverage from {3e-5, 1e-4, 3e-4}).
- Evaluate: trajectories to t = 3 on 3000-4999, read by the SFT reader (seed 0, shown) at t1 and t3; coverage.
- Drop the "query-agent RL gain" claim (say "a supervised best-of-8 agent does as well") if GRPO-query − SFT-query F1
  at t1 is < 1.0 mean, SFT reader. Keep it if that difference has 95% lower bound > 0 and mean >= 1.0. Otherwise
  unresolved.

## 0e — MuSiQue and 2WikiMultihopQA, zero-shot

Do the HotpotQA rankings travel?
- 1,000 dev questions each (MuSiQue-Ans, 2WikiMultihopQA), 2 blocks of 500, each block its own corpus from its
  questions' paragraphs. No training. Original query agent vs untrained query agent; SFT seed 0 vs GRPO seed 0
  reader; shown; t1 and t3.
- If on either dataset the reader ranking reverses (GRPO − SFT at t1 with 95% lower bound > 0) or the query-agent gain
  does (GRPO-query − untrained-query with 95% upper bound < 0), the paper limits that conclusion to HotpotQA.

## 0f — reader SFT on real pools

- SFT reader trained on real frozen-query pools: for the 4,000 TRAIN questions, trajectories to t = 3 from the
  original query agent over a corpus of each training block's paragraphs; targets are the gold answers; examples at
  t1, t2 and t3 mixed equally. View = the 0b winner (hidden if ADOPT, else shown). Same LoRA, lr 1e-4, 250 steps x 8.
- Read on 3000-4999 at t1 and t3 in that view.
- It counts as a contribution only if its t3 F1 beats the best visibility control (the better of 0b's shown and
  hidden seed-avg readers at t3) by >= +1.0 mean with 95% lower bound > 0. Seed 0 first; seeds 1, 2 before a claim.

## Order and budget

0b (about 4 T4-h), then 0f, 0c, 0d, 0e, one at a time from Kumar's PC; total about 20-30 T4-h, 2026-12-29 to
2027-01-20. A run whose checks fail is fixed and re-run before its numbers are read.

## Amendments

**2026-12-29, 0f design (before any Step 19 data exists; 0b result S0B = NOT ADOPTED, so the view is shown).**
Script `kaggle/step19_realpool_sft_kaggle.py`, analysis `research/mapslab/stage0.py` section S0F.
- Training pools: the 4,000 TRAIN questions of Steps 6a/11 in 4 blocks of 1,000 (in Step 6a's shuffled order); each
  block's corpus = the gold and distractor paragraphs of its questions; one trajectory per question from the original
  query agent to t = 3 (Step 15 orchestration: top-3 unseen, duplicate guard 0.92 with one retry, greedy).
- Training: Step 11 recipe (lr 1e-4, 250 steps x 8 prompts, LoRA r16/a32 q,k,v,o, Step 11's question batches); for
  each sampled question the pool step t is drawn uniformly from {1, 2, 3}; queries shown; seed 0, fresh LoRA.
- Read: Step 15's pools on 3000-4999 (>= 98% identical queries), shown, t1 and t3.
- F0 = real-pool t3 − control t3, control = whichever of the seed-avg shown (Step 15) and hidden (Step 18) SFT readers
  has the higher mean t3 F1 on these questions (hidden, 59.86 vs 58.72). Verdict: CONTRIBUTION if mean >= +1.0 and
  95% lower bound > 0 (with seed 0 only, seeds 1 and 2 must run before any claim); NOT A CONTRIBUTION if 95% upper
  bound < +1.0; otherwise UNRESOLVED. Descriptive: real − shown at t1 and t3, real t3 − t1 (all; covered at t1).

**2026-12-30, 0f seeds 1 and 2 (after seed 0 gave F0 +1.99 [+0.66, +3.33]).** As planned above, seeds 1 and 2 run
with the same script (`SEEDS = (1, 2)`, output tag `step19_realpool_sft_s12`), same real pools (rebuilt, must be
identical). S0F then uses the seed-avg of seeds 0-2 for F0 with the same rule; the claim stands only if that holds.

**2026-12-30, 0c design (before any Step 20 data exists).** Script `kaggle/step20_dapo_kaggle.py`, analysis
`research/mapslab/stage0.py` section S0C.
- Step 6a's GRPO loop (questions, synthetic pools, LoRA, 250 steps x 8 prompts, G 4, reward, lr 3e-5, temperature 1,
  seed 0, fresh LoRA) with: dynamic sampling, refills raised from 4 to **9** (up to 80 prompts a step) because S0A
  found only 22-23% of groups informative, so 4 refills (40 prompts) would leave about a third of steps short of 8;
  token-level loss averaging over the batch; no KL term; the clip-higher surrogate (0.2 / 0.28). As in Step 6a there
  is one policy update per batch, so the importance ratio is exactly 1 and the clip never binds: the clip is kept in
  the code but has no effect, and this test is of dynamic sampling + token-level loss + no KL, not of clip-higher.
- Gap closure G and the verdict as in the 0c section above, at t1, against Step 15's seed-avg SFT and GRPO readers;
  t3 descriptive. Run check: >= 95% of steps reach 8 informative groups.

**2026-12-30, 0e design (before any Step 21 data exists).** Script `kaggle/step21_transfer_kaggle.py`, analysis
`research/mapslab/stage0.py` section S0E. Run before 0c and 0d because Kaggle's weekly GPU quota ran out (0c waits for
the reset; 0e is short enough for one Colab session).
- MuSiQue-Ans dev from `dgslibisey/MuSiQue` (validation, answerable only), 2WikiMultihopQA dev from
  `framolfese/2WikiMultihopQA` (validation, HotpotQA layout). 1,000 questions each by a seed-0 permutation, blocks
  0-499 and 500-999; gold titles = supporting paragraphs (MuSiQue `is_supporting`, 2Wiki `supporting_facts`).
- MuSiQue F1/EM take the max over the answer and its aliases (`f1_main` = answer only, descriptive).
- The rule is applied at t1 (pre-registered above); t3 descriptive.

**2026-12-30, 0d design (before any Step 22 data exists).** Script `kaggle/step22_query_sft_kaggle.py`, analysis
`research/mapslab/stage0.py` section S0D.
- Matched to Step 6b: its TRAIN questions (2,000 after a Random(1) shuffle; first 200 = E1), its TRAIN corpus and
  starting states (pool after the first retrieval, gold still missing), its 200 steps x 8 states in the same order,
  8 sampled queries per state at temperature 1, and its reward (gold gain − 0.2 dup − 0.2 empty). The 8 queries come
  once from the untrained agent; the best (ties: the first) is the SFT target; 1,600 pairs, 200 steps x 8, fresh LoRA.
- LR from {3e-5, 1e-4, 3e-4} by the highest mean gold gain of the greedy query on Step 6b's E1 states.
- Pools on 3000-4999 to t = 3 with the picked agent (Step 15 orchestration), read by the SFT reader seed 0 (shown) at
  t1 and t3; compared with Step 15's GRPO-query pools read by the same reader. Rule at t1 as above; t3 and coverage
  descriptive.

**2027-01-02, 0c seeds 1-2 (before any seed 1-2 data exists; Kumar chose to run them).** Seed 0 gave gap closure
134% at t1 (DAPO − GRPO +2.40 [+1.37, +3.41]), so the rule needs seeds 1 and 2 before a claim. Same script
(`kaggle/step20_dapo_kaggle.py`), unchanged training and evaluation; `STEP20_SEEDS=1` and `STEP20_SEEDS=2` run as two
separate jobs with tags `step20_dapo_s1`, `step20_dapo_s2` (seed enters via `reinit(seed)`, `torch.manual_seed(seed)`
and the per-step batch RNG `Random(seed*100003+step)`). S0C pools the seed files and applies the same rule to the
3-seed mean DAPO reader at t1; t3 descriptive. Seed 0's run check (8 informative groups on >= 95% of steps) failed at
94.0%; it is reported per seed and does not change the verdict rule.

## Deviations

- 2026-12-30, Step 21 (0e): the smoke run crashed in a run check (`.query` read pandas' method, not the column);
  fixed in ef78622 before any full-run data. No analysis or rule change. Runs 0e and 0d go to Colab (CLI) because
  Kaggle's weekly GPU quota ran out.
- 2026-12-30, Step 20 (0c): moved to Colab (Kumar: "use colab if kaggle not there"); added a mid-training checkpoint
  every 25 steps so a dropped Colab session can resume. Training, data and rules unchanged; before any full-run data.
