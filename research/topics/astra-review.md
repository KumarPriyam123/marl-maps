# External review: GPT Astra, 2026-12-18

Pasted by Kumar from GPT Astra's assessment of commit `6a85f11`. Kept verbatim in substance (tables
reformatted) so the harness and the debate can refer to it.

## 1. Verdict

A strong capstone and a promising empirical research project. Current algorithmic novelty is limited.

| Dimension | Assessment |
|---|---|
| Engineering implementation | 8.5/10 |
| Experimental methodology | 7/10 |
| Architectural novelty | 3/10 |
| Algorithmic novelty | 3/10 |
| Empirical contribution | 7/10 |
| Current publication readiness | 5/10 |

## 2. Comparison with existing research

| Work | Overlap with MARL-MAPS | Threat |
|---|---|---|
| TRIO (EMNLP 2026 Findings) | Same three agents, separate GRPO optimisation, sufficiency judgment, closely matching prompts | Very high |
| Stop-RAG (2025) | Offline trajectories and learned optimal stopping (Appendix C, Eq. 21: binary classifier comparing current stopping reward with best future return) | Very high |
| GTA-RAG (2026) | Rewards retrieval of previously missing evidence | High |
| MMOA-RAG (2025) | Joint multi-agent RL for RAG | High |
| OPERA (AAAI 2026) | Agent-specific rewards and progressive GRPO | High |
| HiPRAG (2025-26) | Process rewards and retrieval efficiency | Significant |
| DAVID-GRPO (2026) | Resource-constrained RL with 1.5B models | Significant |
| PRISMA (Nov 2026 revision) | Decoupled agent training, memory, evidence verification | Significant |

## 3. Additional experiments on the saved results (200 held-out questions, 10,000 paired bootstrap samples)

A. GRPO at an identical budget (exactly one extra search): trained 1.5B 56.65 vs untrained 40.25 F1,
+16.39 [+10.31, +22.65]. Strongest defensible result.

B. Controller necessity: random allocation of identical search counts 52.27; judge-confidence ranking 55.32;
3-feature logistic regression 56.22 (152 searches); full 9-feature policy 56.39 (149); always one search 56.65 (200).
9-feature vs 3-feature: +0.17 [-0.50, +1.00].

C. Trained 1.5B: gold coverage 34.5 / 66.5 / 76.0 / 82.5% at 0-3 extra searches, F1 43.25 / 56.65 / 56.39 / 56.47.
Of 133 questions fully covered after one search, 18 worsened with further retrieval and 9 improved.

## 4. Claims to correct

| Current claim | Defensible interpretation |
|---|---|
| Multi-agent RL | Independently trained RL agents with an offline learned stopping policy |
| 1.5B matches 7B | Similar observed F1, difference CI -5.65 to +4.41; equivalence unproven |
| 5x less compute | About 5.2x lower calls x parameters estimate |
| 32% fewer retrievals | 31.6% fewer extra searches, or 17.3% fewer total retrievals |
| Calibrated answer confidence | Calibrated probability of supporting-title coverage |
| Competitive with published HotpotQA results | Unestablished: custom 9,769-passage corpus |

## 5. Proposed direction

"Can small language models learn efficient multi-hop retrieval through evidence-based rewards without expensive
answer-based supervision?" Compare the title-coverage reward (MARL-MAPS) with TRIO's answer-improvement reward.

| Phase | Definition of done | Failure guarded against |
|---|---|---|
| 1. Reward comparison | Title coverage, answer-F1 gain, SFT and untrained baselines | Existing reward designs explaining the gains |
| 2. Evidence utilisation | How extra evidence affects 1.5B, 3B and 7B readers | Confusing retrieval quality with reasoning quality |
| 3. Controller ablation | Simple confidence, fixed budgets, Stop-RAG, this controller | Unnecessary architectural complexity |
| 4. Generalisation | HotpotQA, 2Wiki, MuSiQue, larger corpora, multiple seeds | Benchmark-specific improvements |
| 5. Efficiency | Actual tokens, latency, GPU time, training cost | Misleading compute estimates |

## 6. Publication potential

Capstone: strong. Workshop: reasonable after revisions. ACL/EMNLP Findings: potential with stronger experiments and a
distinct empirical contribution. Main track / ICLR: current novelty insufficient.
