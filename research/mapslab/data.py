"""Loading the logged trajectories.

One CSV row = one question x one step t (t extra searches done before answering).
The loader and the optimal-stopping labels are the ones Step 4 used, imported from
``scripts/step4_policy.py`` so every number here is computed the same way as RESULTS.md.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import step4_policy as sp  # noqa: E402

LAM = sp.PRIMARY_LAMBDA
CHEAP = list(sp.CHEAP)
PARAMS_B = {"7B": 7.62, "1.5B_base": 1.54, "1.5B_grpo": 1.54}


@dataclass
class Pipeline:
    name: str
    train: pd.DataFrame | None    # questions 400-799 (policy training)
    test: pd.DataFrame            # questions 800-999 (held out)
    params_b: float


def path(name: str) -> str:
    return os.path.join(RESULTS, name)


def exists(name: str) -> bool:
    return os.path.exists(path(name))


def load_steps(name: str, lam: float = LAM) -> pd.DataFrame:
    d, _ = sp.load(path(name))
    d = sp.add_labels(d, lam)
    d["gold_covered"] = d["gold_covered"].fillna(0.0)
    return d


def load_pipelines(lam: float = LAM) -> dict[str, Pipeline]:
    """The three held-out pipelines of Step 6c, restricted to their common questions."""
    pipes = {}
    for p in ("1.5B_base", "1.5B_grpo"):
        pipes[p] = Pipeline(p, load_steps(f"step6c_{p}_train_steps.csv", lam),
                            load_steps(f"step6c_{p}_test_steps.csv", lam), PARAMS_B[p])
    pipes["7B"] = Pipeline("7B", load_steps("step4_n400_steps.csv", lam),
                           load_steps("step5_n200_steps.csv", lam), PARAMS_B["7B"])
    common = set.intersection(*(set(p.test.id) for p in pipes.values()))
    for p in pipes.values():
        p.test = p.test[p.test.id.isin(common)].reset_index(drop=True)
    return pipes


def frozen_7b_policy() -> dict:
    return json.load(open(path("step4_policy.json")))["deploy_policy"]
