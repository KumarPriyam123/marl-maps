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
