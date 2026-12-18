"""Paired statistics over questions: bootstrap CIs, equivalence (TOST), sign counts."""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 10_000
SEED = 0


def _diff(a: pd.DataFrame, b: pd.DataFrame, col: str) -> np.ndarray:
    """b - a per question, aligned on id. a and b hold one row per question."""
    a, b = a.set_index("id")[col], b.set_index("id")[col]
    ids = a.index.intersection(b.index)
    return (b.loc[ids] - a.loc[ids]).astype(float).values


def boot_means(d: np.ndarray, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    return d[idx].mean(axis=1)


def paired(a, b, col="f1", scale=100.0, n=N_BOOT, seed=SEED) -> dict:
    """Mean of b - a with a 95% percentile-bootstrap CI (same recipe as step4_policy.paired)."""
    d = _diff(a, b, col)
    bo = boot_means(d, n, seed)
    return {"mean": round(scale * d.mean(), 2),
            "ci95": [round(scale * np.percentile(bo, 2.5), 2), round(scale * np.percentile(bo, 97.5), 2)],
            "p_le_0": round(float((bo <= 0).mean()), 4), "n": int(len(d))}


def tost(a, b, margin: float, col="f1", scale=100.0, n=N_BOOT, seed=SEED) -> dict:
    """Equivalence of b and a within +-margin (in scaled units): the 90% CI must sit inside."""
    d = _diff(a, b, col) * scale
    bo = boot_means(d, n, seed)
    lo, hi = np.percentile(bo, 5), np.percentile(bo, 95)
    return {"margin": margin, "ci90": [round(float(lo), 2), round(float(hi), 2)],
            "equivalent": bool(-margin < lo and hi < margin),
            "smallest_margin_shown": round(float(max(abs(lo), abs(hi))), 2)}


def signs(a, b, col="f1") -> dict:
    d = _diff(a, b, col)
    return {"better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()),
            "same": int((np.abs(d) <= 1e-9).sum())}
