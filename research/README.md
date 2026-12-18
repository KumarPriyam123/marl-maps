# MARL-MAPS research harness

Two parts, one folder:

| Part | What it does | Run |
|---|---|---|
| `mapslab/` | Offline analyses of the saved trajectories in `results/`: claims audit (P0), evidence utilisation (P2), controller ablation (P3), efficiency (P5), plus a registry of the new GPU experiments (P1, P2b, P4) that analyses their result files as soon as they land. | `python -m research.mapslab.run` |
| `harness/` | [KumarPriyam123/harness](https://github.com/KumarPriyam123/harness) as a submodule: Claude Code and Codex research a question, question each other and peer-review a cited answer. Used to discuss the plan with GPT (Codex). | see below |

The phases come from GPT Astra's review, kept in [`topics/astra-review.md`](topics/astra-review.md).
Output: [`out/REPORT.md`](out/REPORT.md) and `out/results.json` (regenerated, do not edit).
New runs: follow [`PROTOCOL.md`](PROTOCOL.md).

## Setup

```bash
git submodule update --init          # fetches research/harness
pip install numpy pandas scikit-learn pytest
python -m research.mapslab.run       # ~10 s on a laptop CPU
python -m pytest research/tests -q
```

## Discuss with GPT (Codex) through the harness

Needs Node.js 22+, Codex CLI (`codex login`) and Claude Code signed in. From the repo root:

```powershell
node research/harness/harness.mjs doctor
node research/harness/harness.mjs run --question-file research/topics/marl-maps-next-steps.txt --agents claude,codex --rounds 2 --out research/runs
node research/harness/harness.mjs status --follow
```

`HARNESS_CODEX_MODEL` picks the GPT model Codex uses. Reports land in `research/runs/<run>/report.md`.
Write a new question as a file in `topics/` and update its "Established" list from `out/REPORT.md` first, so the
panel builds on measured numbers.
