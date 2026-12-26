# Closeout pre-registration: reader seeds and confirmation on untouched questions

Written 2026-12-26, before any reader seeds are trained and before any data from questions 3000-4999 exist
(checked by section A6: no saved result touches blocks 3000 or 4000). Committed to `main` before the runs; the
commit hash of this file is the time stamp. Rules come from the 2026-12-24 panel
(`research/runs/research-2026-12-24T15-44-10-458Z-lxIy4y/report.md`, step 3). Analysis code:
`research/mapslab/confirm.py` (section A8), committed with this file. Any later change is listed under
"Deviations" with its reason.

## Readers (six, plus the untrained reference)
- SFT reader, recipe frozen from Step 11: LoRA r 16 / alpha 32 on q,k,v,o; 250 steps x 8 prompts; lr 1e-4;
  cross-entropy on the gold answer + end of turn. Seed 0 = `adapters/step11_sft`; seeds 1 and 2 new (Step 14).
- GRPO reader, recipe frozen from Step 6a (lr 3e-5 confirmed by Step 13): G 4, KL 0.02, reward F1 + 0.5 EM.
  Seed 0 = `adapters/step6a`; seeds 1 and 2 new (Step 14).
- A training seed changes only the per-step batch order (`random.Random(seed * 100003 + step)`), the LoRA
  initialisation, dropout and (GRPO) rollout sampling. Training questions, the E1 questions, evidence-pool
  construction and all hyper-parameters are frozen. Every seed's E1 score (300 held-out TRAIN questions) is
  reported; no seed is dropped or re-run for its score.

## Confirmation data (Step 15)
- HotpotQA distractor validation questions 3000-3999 and 4000-4999, each block with its own corpus built like
  every earlier block. Untouched by all earlier steps.
- Pools: one trajectory per question from the original query agent (seed 0, `adapters/step6b/query`) to t = 3,
  with the Step 8 orchestration (duplicate guard 0.92 with one retry, unseen-only top-3 retrieval). Every reader
  reads the identical pools.
- Reading: queries shown (the pipeline prompt), t = 1 and t = 3, greedy, 24 new tokens, repetition_penalty 1.0.

## Primary contrast (C1)
Seed-averaged SFT − GRPO F1 at t1: per question, mean F1 of the three SFT readers minus mean F1 of the three
GRPO readers, in points; mean over the 2,000 questions; 95% interval from a paired bootstrap over questions
stratified by block (10,000 resamples, seed 0).
"SFT beats GRPO" is KEPT only if all hold:
1. mean > 1 F1;
2. 95% lower bound > 0;
3. the mean is positive in both blocks;
4. no dependence on one seed: the seed-averaged contrast stays > 0 when any single reader seed (any one of the
   six readers) is left out, i.e. all six leave-one-out means are positive.
Otherwise the superiority headline is WITHDRAWN. Individual seeds are reported because the question bootstrap
conditions on trained checkpoints. The Step 11 equivalence criterion (GRPO − SFT 90% interval within ±2 F1)
is reported separately for the seed-averaged contrast.

## Secondary contrasts
- C2, SFT t3 − t1 (seed-averaged SFT readers, all questions): claim a practically meaningful gain only if the
  95% lower bound > +1 F1 and the mean is positive in both blocks; claim negligible change only if the 90%
  interval lies inside ±1 F1; otherwise unresolved.
- C3, covered-at-t1 loss: the same t3 − t1 for SFT on questions whose supporting titles are all in the pool at
  t1. Reported with its 95% interval; "replicated loss" only if the 95% upper bound < 0.
- C4, descriptive: every reader's F1/EM at t1 and t3, per seed and per block; GRPO t3 − t1; SFT − GRPO at t3.

## Validity checks (must pass, else the run is repeated, not analysed)
Both blocks complete; every reader reads every pool; no empty answers (< 5%); no prompt truncated; the seed-0
readers' E1 reproduce Step 11 / Step 6a (71.53 and 67.93, ±0.5); questions 3000-4999 only.

## Deviations
None yet.
