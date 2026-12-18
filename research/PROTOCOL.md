# Protocol for new runs

New GPU runs feed the harness by writing one CSV per arm into `results/`, in the same schema as
`results/step6c_1.5B_grpo_test_steps.csv`: one row per question x step `t` (t = 0..3 extra searches),
every question with all four steps.

## Required columns

`id, qtype, question, gold, t, query, judge_raw, verdict, conf, n_new_last, top_score_last, mean_score_last,
qsim_last, dup_last, pool_size, pred, pred_words, pred_changed, pred_in_pool, em, f1, gold_covered, gold_any`

`gold_covered` = all supporting titles are in the pool at step t. `verdict` = judge said sufficient.

## Columns that close Phase 5 (log them in every new run)

`prompt_tokens, completion_tokens, latency_s` per step, measured on one serving stack (vLLM, same GPU type, same
batch size) for every model. Add `gpu_s` if available. Training cost goes in the arm's summary JSON as
`train_gpu_hours`.

## File names the harness looks for

| Phase | File | Arms |
|---|---|---|
| P1 reward comparison | `results/p1_{arm}_test_steps.csv` | `untrained`, `sft`, `grpo_title_coverage`, `grpo_answer_gain`, `grpo_hybrid` (suffix `_seed{k}` allowed) |
| P2b reader size | `results/p2_reader_{arm}_test_steps.csv` | `1.5B_base`, `1.5B_grpo`, `3B_base`, `3B_grpo`, `7B` |
| P4 generalisation | `results/p4_{dataset}_{system}_seed{k}_test_steps.csv` | `hotpotqa`, `2wiki`, `musique` |

Rules carried over from the repo: held-out questions 800-999 are never used for training or for choosing anything;
one answer agent is held fixed across P1 arms; P2b readers all read the SAME frozen pools.

Then run `python -m research.mapslab.run`; the "New experiments" section of `research/out/REPORT.md` fills in.
