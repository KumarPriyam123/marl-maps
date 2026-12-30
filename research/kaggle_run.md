# Running a Kaggle step from the CLI

Needs the Kaggle CLI signed in (`python -m kaggle config view`, credentials in `~/.kaggle/kaggle.json`).
A CLI run has no secret attached, so the script reads its inputs from the public repo and leaves its
results in the notebook Output; download them and commit them to `results/`.

```powershell
mkdir $env:TEMP\step7; cd $env:TEMP\step7
copy C:\Projects\marl-maps\kaggle\step7_samepool_kaggle.py .
# kernel-metadata.json (replace USER with your Kaggle user name):
@'
{"id": "USER/marl-maps-step7-samepool", "title": "marl-maps step7 samepool",
 "code_file": "step7_samepool_kaggle.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
'@ | Set-Content kernel-metadata.json
python -m kaggle kernels push -p .                       # smoke run (SMOKE defaults to on)
python -m kaggle kernels status USER/marl-maps-step7-samepool
python -m kaggle kernels output USER/marl-maps-step7-samepool -p out
```

For the full run, change the `SMOKE = ...` line to `SMOKE = False`, push again, wait, download, then copy
`step7_samepool_eval.csv` and `step7_samepool_summary.json` from `out/` into `results/` and run
`python -m research.mapslab.run`.

## Step 8 (fresh-question confirmation, pre-registered in `research/PREREG_step8.md`)

Same steps with `kaggle/step8_fresh_kaggle.py`, kernel id `USER/marl-maps-step8-fresh`, code_file
`step8_fresh_kaggle.py`. Smoke run first (12 questions, ~10 min, all checks must PASS), then set
`SMOKE = False` (questions 1000-2999, about 3-4 h on one T4). Copy `step8_fresh_eval.csv`,
`step8_fresh_traj.csv` and `step8_fresh_summary.json` into `results/` and run
`python -m research.mapslab.run` (section P8). Do not change the analysis after seeing the data;
log any deviation at the end of the pre-registration.

## Step 9 (replay of questions 800-999, workshop plan step 2)

Same steps with `kaggle/step9_replay_kaggle.py`, kernel id `USER/marl-maps-step9-replay`. Smoke first
(12 questions), then `SMOKE = False` (200 questions, under 1 h on one T4). Copy `step9_replay_eval.csv`,
`step9_replay_traj.csv` and `step9_replay_summary.json` into `results/`, run `python -m research.mapslab.run`
(section A2).

## Step 10 (short-answer prompt control, workshop plan step 3)

Same steps with `kaggle/step10_terse_kaggle.py`, kernel id `USER/marl-maps-step10-terse`. Smoke first,
then `SMOKE = False` (2 blocks, about 1.5-2 h on one T4). Copy `step10_terse_eval.csv` and
`step10_terse_summary.json` into `results/` and run `python -m research.mapslab.run` (section A3).

## Step 11 (SFT reader baseline, workshop plan step 4)

Same steps with `kaggle/step11_sft_kaggle.py`, kernel id `USER/marl-maps-step11-sft`. Smoke first (5 training
steps per learning rate, 12 questions, ~20 min), then `SMOKE = False`: three LoRA-SFT runs (learning rates 3e-5,
1e-4, 3e-4, 250 steps each, matched to Step 6a), the best on the 300 held-out TRAIN questions re-reads the Step 8
pools at t1 and t3 (2 blocks, about 2.5-3.5 h on one T4 in all). Copy `step11_sft_eval.csv`,
`step11_sft_train_log.csv` and `step11_sft_summary.json` into `results/` and `step11_sft_adapter/` into
`adapters/step11_sft/`, then run `python -m research.mapslab.run` (section A4).

## Step 12 (query-agent seed replication, workshop plan step 5)

`kaggle/step12_qseed_kaggle.py`, one kernel per training seed, which can run side by side:
`USER/marl-maps-step12-qseed1` and `USER/marl-maps-step12-qseed2`. In each temp copy set the line
`TRAIN_SEED = int(os.environ.get("STEP12_SEED", "1"))` to the seed (1 or 2). Smoke first (4 GRPO steps,
16 questions), then `SMOKE = False` (200 GRPO steps, about 2 h, then the fresh questions at t1, about 1 h).
Copy `step12_qseed{S}_{eval,traj,valid,train_log,ckpt_e1}.csv` and `_summary.json` into `results/` and
`step12_qseed{S}_adapter/` into `adapters/step12_qseed{S}/`, then run `python -m research.mapslab.run` (section A5).

## Step 13 (GRPO reader learning-rate sweep, closeout step 2 of the 2026-12-24 panel)

`kaggle/step13_grpo_lr_kaggle.py`, kernel id `USER/marl-maps-step13-grpo-lr`. Smoke first (3 GRPO steps per new
learning rate, 12 questions), then `SMOKE = False`: two new GRPO reader runs (1e-5, 1e-4; 3e-5 reuses
`adapters/step6a`), about 3.5 h; if a new rate wins on E1, its reader re-reads the Step 8 pools (about 2.5 h).
Copy `step13_grpo_lr_summary.json`, `_train_log.csv` and, if present, `_eval.csv` into `results/` and, if present,
`step13_grpo_lr_adapter/` into `adapters/step13_grpo_lr/`; run `python -m research.mapslab.run` (A6, A7).

## Steps 14-15 (reader seeds + confirmation, closeout step 3; pre-registered in `research/PREREG_closeout.md`)

Step 14, `kaggle/step14_reader_seeds_kaggle.py`, two kernels side by side: `USER/marl-maps-step14-sft` and
`USER/marl-maps-step14-grpo`; in each temp copy set `METHOD = "sft"` or `METHOD = "grpo"` on the METHOD line.
Smoke first (3 steps per seed), then `SMOKE = False` (SFT about 1.5 h, GRPO about 3.5-4 h). Copy
`step14_{method}_summary.json` and `_train_log.csv` into `results/` and each `step14_{method}_seed{S}_adapter/`
into `adapters/step14_{method}_seed{S}/`, commit and push (Step 15 fetches the adapters from main).

Step 15, `kaggle/step15_confirm_kaggle.py`, kernel `USER/marl-maps-step15-confirm`, only after Step 14 is on main.
Smoke (12 questions of block 3000), then `SMOKE = False` (questions 3000-4999, about 5 h). Copy
`step15_confirm_eval.csv`, `_traj.csv`, `_summary.json` into `results/`, run `python -m research.mapslab.run` (A8).
Do not change `research/mapslab/confirm.py` after seeing the data; log deviations in the pre-registration.

## Steps 16-17 (query-reader compatibility + adaptive system, closeout steps 4-5; `research/PREREG_closeout_steps45.md`)

Two independent kernels, side by side. Step 16, `kaggle/step16_qcompat_kaggle.py`, kernel `USER/marl-maps-step16-qcompat`:
smoke (16 questions of block 1000), then `SMOKE = False` (query seeds 1 and 2 to t = 3 on questions 1000-2999, SFT
reader at t1/t3, about 2.5-3 h). Step 17, `kaggle/step17_adaptive_kaggle.py`, kernel `USER/marl-maps-step17-adaptive`:
smoke (16 questions of block 3000, 4 live), then `SMOKE = False` (questions 3000-4999 with judge and SFT reader at
t = 0..3, plus 200 live-timed questions, about 2.5-3.5 h). Copy `step16_qcompat_{eval,traj}.csv` + `_summary.json` and
`step17_adaptive_{steps,live,traj}.csv` + `_summary.json` into `results/`, run `python -m research.mapslab.run`
(A9, A10). Do not change `qcompat.py`, `adaptive.py` or the frozen policy after seeing the data.

## Stage 0 (`research/PREREG_stage0.md`)

0b, Step 18, `kaggle/step18_hidden_sft_kaggle.py`, kernel `USER/marl-maps-step18-hidden-sft` (GPU T4, internet on).
Smoke first (3 steps per seed, 12 questions of block 3000, about 20 min), then `SMOKE = False` (three SFT readers
trained with query lines hidden, about 1.5-2 h, then Step 15's pools on questions 3000-4999 read hidden at t1/t3,
about 2 h). Copy `step18_hidden_sft_{eval,traj}.csv`, `_train_log.csv`, `_summary.json` into `results/` and each
`step18_hidden_sft_seed{S}_adapter/` into `adapters/step18_hidden_sft_seed{S}/`, run `python -m research.mapslab.run`
(S0B). Do not change `research/mapslab/stage0.py` after seeing the data. If Kaggle's GPU quota is used up, run the
same file on Colab (GPU runtime, split at the `# %% CELL` markers): outputs land in the working folder.

0f, Step 19, `kaggle/step19_realpool_sft_kaggle.py`, kernel `USER/marl-maps-step19-realpool-sft`. Smoke (48 TRAIN
questions, 3 steps, 12 questions of block 3000), then `SMOKE = False` (real pools for 4,000 TRAIN questions, seed 0
SFT, Step 15 pools read shown at t1/t3; about 3-4 h). Copy `step19_realpool_sft_{eval,traj,train_traj}.csv`,
`_train_log.csv`, `_summary.json` into `results/` and `step19_realpool_sft_seed0_adapter/` into
`adapters/step19_realpool_sft_seed0/`, run `python -m research.mapslab.run` (S0F).

0c, Step 20, `kaggle/step20_dapo_kaggle.py`, kernel `USER/marl-maps-step20-dapo`. Smoke (3 steps, 12 questions),
then `SMOKE = False` (DAPO reader seed 0, 250 steps with dynamic sampling, then Step 15 pools read shown at t1/t3;
about 5-7 h). Copy `step20_dapo_{eval,traj}.csv`, `_train_log.csv`, `_summary.json` into `results/` and
`step20_dapo_seed0_adapter/` into `adapters/step20_dapo_seed0/`, run `python -m research.mapslab.run` (S0C).

0e, Step 21, `kaggle/step21_transfer_kaggle.py`, kernel `USER/marl-maps-step21-transfer` or Colab (GPU runtime).
Smoke (12 questions of the first block of each dataset), then `SMOKE = False` (1,000 MuSiQue + 1,000 2Wiki dev
questions, two query agents, SFT and GRPO readers, t1/t3; about 2.5-3.5 h). Copy `step21_transfer_{eval,traj}.csv`,
`_summary.json` into `results/`, run `python -m research.mapslab.run` (S0E).

0d, Step 22, `kaggle/step22_query_sft_kaggle.py`, kernel `USER/marl-maps-step22-query-sft` or Colab (GPU runtime).
Smoke (3 steps, 12 questions), then `SMOKE = False` (best-of-8 targets for 1,600 states, three query-SFT runs, pools
on 3000-4999 read by the SFT reader; about 2.5-3.5 h). Copy `step22_query_sft_{eval,traj,targets}.csv`,
`_train_log.csv`, `_summary.json` into `results/` and the picked `step22_query_sft_lr*_adapter/` into
`adapters/step22_query_sft/`, run `python -m research.mapslab.run` (S0D).
