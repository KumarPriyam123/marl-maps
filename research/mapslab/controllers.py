"""Stop controllers, all scored exactly on logged trajectories.

Stopping at step t returns the answer logged at t, so every controller is compared on
the same questions and the same answers. ``picks`` = one row per question (the row at
which the controller stopped).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data

sp = data.sp

# The three-feature controller of the review did not name its features. My pick: the
# step count, the judge's confidence and how much the last search added.
THREE = ["t", "conf_logit", "n_new_last"]


def run(d: pd.DataFrame, mask) -> pd.DataFrame:
    return sp.run_policy(d, np.asarray(mask))


def fixed(d, k):
    return run(d, d.t == k)


def judge_stop(d):
    return run(d, d.verdict == 1)


def oracle(d):
    return run(d, d.y == 1)


def logreg(train, test, feats, lam=data.LAM):
    model, theta = sp.fit_policy(train, feats, "logreg", lam)
    return run(test, model.predict_proba(test[feats])[:, 1] >= theta), {"theta": theta}


def frozen_7b(test):
    pol = data.frozen_7b_policy()
    x = test[pol["features"]].astype(float).values
    z = ((x - np.array(pol["mean"])) / np.array(pol["scale"])) @ np.array(pol["coef"]) + pol["intercept"]
    return run(test, 1 / (1 + np.exp(-z)) >= pol["theta"]), {"theta": pol["theta"]}


def learned_fixed_budget(train, test, lam=data.LAM):
    """Best single budget k chosen on the training questions (no state used at all)."""
    tmax = int(train.t.max())
    k = max(range(tmax + 1), key=lambda k: (fixed(train, k).pipe(lambda p: (p.f1 - lam * p.t).mean()), -k))
    return fixed(test, k), {"k": k}


def value_regression(train, test, lam=data.LAM):
    """Stop-RAG-style value baseline: regress the advantage of stopping now,
    R(t) - max_{t'>t} R(t'), with gradient boosting on the same nine features; stop when
    the predicted advantage is >= 0. Same information as the classifier, different target."""
    rows = train[train.t < train.t.max()]
    target = rows.R - rows.best_later
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
    m.fit(rows[data.CHEAP], target)
    return run(test, m.predict(test[data.CHEAP]) >= 0), {}


# --- matched-budget allocation ---------------------------------------------------------

def allocate(test: pd.DataFrame, need: pd.Series, budget: np.ndarray) -> pd.DataFrame:
    """Give the largest budgets to the questions with the highest ``need`` (indexed by id).
    ``budget`` is the multiset of extra-search counts to hand out (one per question)."""
    ids = need.sort_values(ascending=False, kind="mergesort").index
    ks = np.sort(np.asarray(budget))[::-1]
    want = pd.DataFrame({"id": ids, "t": ks.astype(float)})
    return test.merge(want, on=["id", "t"])


def confidence_ranked(test, budget):
    """Low judge confidence at t=0 -> more searches."""
    c0 = test[test.t == 0].set_index("id").conf_logit
    return allocate(test, -c0, budget)


def random_matched(test, budget, n_seeds=200, seed=0):
    """Expected F1/EM per question when the same budget multiset is dealt at random."""
    rng = np.random.default_rng(seed)
    ids = test[test.t == 0].id.values
    acc = []
    for _ in range(n_seeds):
        acc.append(allocate(test, pd.Series(rng.random(len(ids)), index=ids), budget)
                   [["id", "f1", "em", "t"]])
    return pd.concat(acc).groupby("id", as_index=False).mean()


def score(picks, params_b, lam=data.LAM):
    s = sp.score(picks, lam, False)
    s["total_extra_searches"] = int(round(picks.t.sum()))
    s["llm_calls_x_params_B"] = round(s["llm_calls"] * params_b, 2)
    return s
