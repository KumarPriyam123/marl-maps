"""Synthetic checks of the harness's statistics and controllers (no result files needed).

    python -m pytest research/tests -q
"""
import numpy as np
import pandas as pd

from research.mapslab import controllers as C
from research.mapslab import stats


def _traj(n=40, tmax=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        f = np.clip(np.cumsum(rng.normal(0.1, 0.2, tmax + 1)), 0, 1)
        for t in range(tmax + 1):
            rows.append({"id": f"q{i:03d}", "t": float(t), "f1": f[t], "em": float(f[t] > .5),
                         "conf_logit": rng.normal(), "verdict": float(rng.random() < .3)})
    d = pd.DataFrame(rows)
    d["R"] = d.f1 - 0.05 * d.t
    d["best_later"] = d.groupby("id").R.transform(lambda r: r[::-1].cummax()[::-1].shift(-1))
    d["y"] = (d.R >= d.best_later.fillna(-np.inf)).astype(int)
    return d


def test_paired_zero_and_shift():
    a = pd.DataFrame({"id": list("abcd"), "f1": [.1, .2, .3, .4]})
    assert stats.paired(a, a)["mean"] == 0
    b = a.assign(f1=a.f1 + .1)
    r = stats.paired(a, b)
    assert r["mean"] == 10.0 and r["ci95"] == [10.0, 10.0] and r["p_le_0"] == 0


def test_tost():
    a = pd.DataFrame({"id": range(200), "f1": np.random.default_rng(1).random(200)})
    assert stats.tost(a, a, 1.0)["equivalent"]
    assert not stats.tost(a, a.assign(f1=a.f1 + .05), 2.0)["equivalent"]


def test_allocate_matches_budget_and_order():
    d = _traj()
    budget = np.array([3] * 5 + [1] * 10 + [0] * 25)
    need = d[d.t == 0].set_index("id").conf_logit
    picks = C.allocate(d, need, budget)
    assert len(picks) == 40 and picks.t.sum() == budget.sum()
    top = need.sort_values(ascending=False).index[:5]
    assert (picks.set_index("id").loc[top].t == 3).all()


def test_random_matched_keeps_budget():
    d = _traj()
    budget = np.array([2] * 20 + [0] * 20)
    r = C.random_matched(d, budget, n_seeds=20)
    assert len(r) == 40 and abs(r.t.sum() - budget.sum()) < 1e-9


def test_oracle_is_upper_bound_on_reward():
    d = _traj()
    o = C.oracle(d)
    for k in range(4):
        f = C.fixed(d, k)
        assert (o.f1 - .05 * o.t).mean() >= (f.f1 - .05 * f.t).mean() - 1e-12


def test_p2c_on_synthetic_step7_output():
    """Dry run of the analysis on data shaped like kaggle/step7_samepool_kaggle.py output."""
    from research.mapslab import phases
    rng = np.random.default_rng(3)
    rows = []
    for i in range(60):
        for rd, drop in (("1.5B_untrained", 0.0), ("1.5B_grpo", 0.1)):
            for t in range(4):
                rows.append({"set": "pools_grpo", "id": f"q{i}", "t": t, "k": np.nan, "reader": rd,
                             "f1": float(np.clip(0.7 - drop * (t >= 2) + rng.normal(0, .05), 0, 1)),
                             "gold_covered": t >= 1})
            for k in (0, 2, 4, 7, 10):
                rows.append({"set": "controlled", "id": f"q{i}", "t": np.nan, "k": k, "reader": rd,
                             "f1": float(np.clip(0.8 - drop * k / 10 + rng.normal(0, .05), 0, 1)),
                             "gold_covered": True})
    out, md = phases.p2c_samepool(pd.DataFrame(rows))
    did = out["pools_grpo"]["difference_in_differences"]
    assert out["pools_grpo"]["n"] == 60 and did["mean"] < -5 and did["shows_min_effect"]
    assert out["controlled"]["k0_to_k10"]["difference_in_differences"]["mean"] < -5
    assert any("Controlled pools" in line for line in md)


def test_query_effect_on_synthetic_noquery_output():
    from research.mapslab import phases
    rng = np.random.default_rng(5)
    rows = []
    for i in range(50):
        for rd in ("1.5B_untrained", "1.5B_grpo"):
            for s, harm in (("pools_grpo_rerun", 0.15 if rd == "1.5B_grpo" else 0), ("pools_grpo_noquery", 0)):
                for t in range(4):
                    rows.append({"set": s, "id": f"q{i}", "t": t, "k": np.nan, "reader": rd,
                                 "f1": float(np.clip(0.7 - harm * (t == 3) + rng.normal(0, .03), 0, 1)),
                                 "gold_covered": t >= 1})
    out, md = phases.p2c_samepool(pd.DataFrame(rows))
    qe = out["query_text_effect"]
    assert qe["1.5B_grpo"]["mean"] > 10 and abs(qe["1.5B_untrained"]["mean"]) < 3


def _step8_frame(effect=0.10, n=300, seed=1):
    """Synthetic Step 8 output: hiding adds `effect` to the trained reader's t3 F1 on grpo pools."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in (1000, 2000):
        for i in range(n):
            cov = {"pools_grpo": rng.random() < .7, "pools_base": rng.random() < .6}
            base = rng.uniform(0, 1)
            for src in ("pools_grpo", "pools_base"):
                for rd in ("1.5B_untrained", "1.5B_grpo"):
                    for view in ("shown", "hidden"):
                        for t in (1, 3):
                            f = base + rng.normal(0, .1)
                            if src == "pools_grpo" and rd == "1.5B_grpo" and view == "hidden" and t == 3:
                                f += effect
                            rows.append({"block": b, "set": src, "view": view, "id": f"q{i}", "t": t,
                                         "reader": rd, "f1": float(np.clip(f, 0, 1)), "gold_covered": cov[src]})
    return pd.DataFrame(rows)


def test_step8_h1_confirms_and_refutes():
    from research.mapslab import step8
    r, md = step8.analyse(_step8_frame(effect=0.10))
    assert r["H1"]["verdict"] == "confirmed" and r["H1"]["mean"] > 5
    assert abs(r["S2_untrained_Q"]["mean"]) < 3
    assert set(r["S7_H1_by_block"]) == {1000, 2000}
    assert any("H1" in line for line in md)
    r0, _ = step8.analyse(_step8_frame(effect=0.0))
    assert r0["H1"]["verdict"] == "refuted"


def test_audit_contrasts_and_stratified_ci():
    from research.mapslab import audit
    df = _step8_frame(effect=0.0)
    df["gold"] = "paris"
    df["pred"] = np.where(df.reader == "1.5B_grpo", "paris", "london")
    df["f1"] = (df.pred == df.gold).astype(float)
    df["em"] = df.f1
    r, md = audit.audit_step8(df)
    sys_ = r["system (trained query + trained reader vs both untrained)"]["shown/t1/f1"]
    assert sys_["mean"] == 100 and sys_["verdict"] == "large gain"
    assert r["query agent only, untrained reader"]["shown/t1/f1"]["verdict"] == "no gain"
    assert any(line.startswith("| system") for line in md)


def test_replay_drop_rule():
    from research.mapslab import replay
    rng = np.random.default_rng(3)
    rows = []
    for i in range(300):
        cov = rng.random() < .7
        for arm, pen in (("R0", "default"), ("R0", "1.0"), ("R1", "1.0")):
            for rd in ("1.5B_untrained", "1.5B_grpo"):
                for view in ("shown", "hidden"):
                    for t in (1, 3):
                        f = .5 + rng.normal(0, .05)
                        if arm == "R0" and pen == "default" and rd == "1.5B_grpo" and view == "hidden" and t == 3:
                            f += .10   # the pilot's hiding effect exists only in the Step 7 pipeline
                        rows.append({"arm": arm, "penalty": pen, "view": view, "id": f"q{i}", "t": t, "reader": rd,
                                     "pred": "x", "f1": f, "gold_covered": cov})
    r, md = replay.analyse(pd.DataFrame(rows), pilot=pd.DataFrame(columns=["set", "id", "t", "reader", "pred"]))
    assert r["drop_vs_step7_pipeline"]["R0/p=1.0"]["verdict"] == "pipeline difference is a leading explanation"
    assert set(r["eligibility"]) == {"retained", "entrants", "leavers"}


def test_terse_gap_closure_and_kappa():
    from research.mapslab import terse
    rng = np.random.default_rng(5)
    n = 400
    w = pd.DataFrame({"block": np.repeat([1000, 2000], n // 2),
                      "f1_1.5B_untrained": rng.uniform(0, .6, n)})
    w["f1_1.5B_grpo"] = w["f1_1.5B_untrained"] + .2
    w["f1_1.5B_terse"] = w["f1_1.5B_untrained"] + .15
    r = terse.gap_closure(w)
    assert abs(r["share_of_gap_closed"]["mean"] - .75) < 1e-6
    assert terse._kappa([1, 0, 1, 1], [1, 0, 1, 1]) == 1.0


def test_sft_contrasts_and_verdicts():
    from research.mapslab import sft
    rng = np.random.default_rng(7)
    rows = []
    for blk in (1000, 2000):
        for i in range(300):
            base = rng.uniform(0, .6)
            cov = bool(i % 2)
            for src in ("pools_grpo", "pools_base"):
                for view in ("shown", "hidden"):
                    for t in (1, 3):
                        for rd, add in ((sft.U, 0), (sft.G, .20), (sft.S, .195), (sft.TERSE, .02)):
                            if rd == sft.TERSE and t == 3:
                                continue
                            f = min(1.0, base + add + rng.normal(0, .02) - (.05 if (rd == sft.G and t == 3) else 0))
                            rows.append({"block": blk, "set": src, "view": view, "id": f"q{blk}_{i}", "t": t,
                                         "reader": rd, "pred": "x", "pred_words": 2, "f1": f, "gold_covered": cov})
    d = pd.DataFrame(rows)
    s8, s11, s10 = (d[d.reader.isin([sft.U, sft.G])], d[d.reader == sft.S], d[d.reader == sft.TERSE])
    r, md = sft.analyse(s8, s11, s10)
    c = r["cells"]["pools_grpo/shown"]
    assert abs(c["grpo_minus_sft"]["mean"]) < 1.5 and c["grpo_minus_terse"]["ci95"][0] > 0
    assert r["verdict"].startswith("GRPO and SFT practically equivalent")
    assert r["extra_evidence_covered_t1"]["pools_grpo/shown"]["grpo_minus_sft"]["mean"] < -3
    assert sft.verdict({"grpo_minus_sft": {"ci95": [1, 5], "ci90": [1.5, 4.5]},
                        "grpo_minus_terse": {"ci95": [2, 6]}}).startswith("GRPO-specific")
    assert sft.verdict({"grpo_minus_sft": {"ci95": [-6, -1], "ci90": [-5.5, -1.5]}}) == "SFT beats GRPO"


def test_qseed_bars_and_verdicts():
    from research.mapslab import qseed
    rng = np.random.default_rng(3)
    ids = [(b, f"q{b}_{i}") for b in (1000, 2000) for i in range(400)]
    def traj(src, p):
        return pd.DataFrame([{"block": b, "id": i, "set": src, "t": 1, "gold_covered": bool(rng.random() < p)} for b, i in ids])
    def ev(src, add):
        return pd.DataFrame([{"block": b, "id": i, "set": src, "t": 1, "view": "shown", "reader": r,
                              "f1": float(np.clip(rng.uniform(0, .8) + add, 0, 1))} for b, i in ids for r in (qseed.U, qseed.G)])
    s8t = pd.concat([traj("pools_base", .5), traj("pools_grpo", .7)])
    s8e = pd.concat([ev("pools_base", 0), ev("pools_grpo", .08)])
    new = {1: (traj("pools_seed1", .7), ev("pools_seed1", .08)), 2: (traj("pools_seed2", .52), ev("pools_seed2", 0))}
    r, md = qseed.analyse(s8t, s8e, new)
    assert r["complete"] and r["per_seed"][0]["clears_bars"] and not r["per_seed"][2]["clears_bars"]
    assert r["verdict"].startswith("stability claim defeated")
    assert qseed.verdict({0: {"coverage_gain": {"mean": 9}, "f1_gain_base_reader": {"mean": 1}},
                          1: {"coverage_gain": {"mean": 9}, "f1_gain_base_reader": {"mean": 0}},
                          2: {"coverage_gain": {"mean": 9}, "f1_gain_base_reader": {"mean": 5}}}).startswith("fixed-reader F1")


def test_grpo_lr_verdicts():
    from research.mapslab import grpo_lr
    summ = {"E1": {"untrained": {"F1": 54.9, "EM": 45}, "grpo": {"1e-05": {"F1": 60, "EM": 50}, "3e-05": {"F1": 67.93, "EM": 60},
                                                                   "0.0001": {"F1": 66, "EM": 58}}},
            "meta": {"chosen_lr": 3e-5, "new_run_wins": False}}
    r, md = grpo_lr.analyse(summ)
    assert r["verdict"].startswith("original learning rate")
    rng = np.random.default_rng(2)
    rows = [{"block": b, "set": "pools_grpo", "view": "shown", "id": f"q{b}{i}", "t": t, "reader": rd,
             "f1": float(rng.uniform()) + (0.0 if rd == grpo_lr.GT else 0.1)}
            for b in (1000, 2000) for i in range(300) for t in (1, 3) for rd in (grpo_lr.S, grpo_lr.GT)]
    d = pd.DataFrame(rows)
    summ["meta"] = {"chosen_lr": 1e-4, "new_run_wins": True}
    r, md = grpo_lr.analyse(summ, d[d.reader == grpo_lr.S], d[d.reader == grpo_lr.GT])
    assert r["verdict"] == "SFT lead persists against the tuned GRPO reader"


def test_confirm_rules():
    from research.mapslab import confirm
    rng = np.random.default_rng(4)
    rows = []
    for b in (3000, 4000):
        for i in range(400):
            base, cov = rng.uniform(0, .7), bool(i % 3)
            for t in (1, 3):
                for r in [confirm.U] + confirm.SFT + confirm.GRPO:
                    add = .0 if r == confirm.U else (.15 if "sft" in r else .12)
                    add += (.03 if t == 3 and not cov else 0) - (.02 if t == 3 and cov and r != confirm.U else 0)
                    rows.append({"block": b, "id": f"q{b}_{i}", "t": t, "view": "shown", "reader": r,
                                 "f1": float(np.clip(base + add + rng.normal(0, .03), 0, 1)), "gold_covered": cov})
    r, md = confirm.analyse(pd.DataFrame(rows))
    assert r["C1"]["kept"] and r["C1"]["verdict"].endswith("KEPT")
    assert r["C3_sft_covered_t3_minus_t1"]["verdict"] == "replicated loss"
    assert confirm.c2_verdict({"ci95": [-.5, .5], "ci90": [-.4, .4], "by_block": {3000: .1, 4000: -.1}}) == "negligible change"


def test_qcompat_rules():
    from research.mapslab import qcompat as Q
    rng = np.random.default_rng(5)
    rows11, rows16, g = [], [], {}
    gain = {"pools_base": 0.0, "pools_grpo": .06, "pools_seed1": .05, "pools_seed2": .07}
    for b in (1000, 2000):
        for i in range(300):
            base = rng.uniform(0, .7)
            for st, add in gain.items():
                for t in (1, 3):
                    r = {"block": b, "id": f"q{b}_{i}", "t": t, "view": "shown", "set": st, "reader": Q.SFT,
                         "f1": float(np.clip(base + add + .01 * (t == 3) + rng.normal(0, .02), 0, 1)),
                         "gold_covered": bool(i % 2)}
                    (rows16 if st.startswith("pools_seed") else rows11).append(r)
    new, s11 = pd.DataFrame(rows16), pd.DataFrame(rows11)
    for k, st in ((0, "pools_grpo"), (1, "pools_seed1"), (2, "pools_seed2")):
        x = Q._col(new if k else s11, st, Q.SFT, 1)
        g[k] = x - 3.0
    r, md = Q.analyse(new, s11, g)
    assert r["verdict"] == "COMPATIBLE"
    assert r["by_query_seed"][1]["Q1_query_gain_t1"]["mean"] > 3
    g[2] = Q._col(new, "pools_seed2", Q.SFT, 1) + 3.0          # GRPO beats SFT clearly on seed 2 -> reversal
    r, _ = Q.analyse(new, s11, g)
    assert r["verdict"] == "REVERSAL"


def _adaptive_data(seed=6, n=300):
    from research.mapslab import adaptive as A
    import json
    from research.mapslab import data as D
    pol = json.load(open(D.path(A.POLICY)))
    rng = np.random.default_rng(seed)
    rows, live = [], []
    for b in (3000, 4000):
        for i in range(n):
            base, conf0 = rng.uniform(0, .8), rng.uniform(.01, .99)
            for t in range(4):
                rows.append({"block": b, "id": f"q{b}_{i}", "t": t, "conf": float(np.clip(conf0 + .1 * t, .01, .99)),
                             "n_new_last": 3, "verdict": conf0 > .5, "f1": float(np.clip(base + .001 * t, 0, 1)),
                             "em": float(base > .5), "query_tok": 0 if t == 0 else 600, "query_sec": 0 if t == 0 else .02,
                             "retr_sec": .002, "read_tok": 900 + 200 * t, "read_sec": .03, "judge_tok": 800,
                             "judge_sec": .01})
            if i < 20:
                for s, sec in (("fixed_t1", 1.0), ("fixed_t3", 2.2), ("adaptive", 1.1)):
                    live.append({"block": b, "id": f"q{b}_{i}", "system": s, "seconds": sec + rng.normal(0, .05),
                                 "f1": base, "t": 1, "llm_calls": 3, "tokens": 2000})
    return pd.DataFrame(rows), pd.DataFrame(live), pol


def test_adaptive_rules():
    from research.mapslab import adaptive as A
    steps, live, pol = _adaptive_data()
    r, md = A.analyse(steps, live, pol)
    s = r["systems"]
    assert s["fixed t3"]["mean_extra_searches"] == 3 and s["fixed t1"]["mean_extra_searches"] == 1
    assert s["matched random"]["mean_extra_searches"] == s["adaptive"]["mean_extra_searches"]
    assert r["rules"]["D4 live latency lower than fixed t3"] and r["rules"]["D1 F1 deficit vs t3 <= 0.5"]
    # F1 here does not depend on which question searches more, so matched random ties adaptive -> not adopted
    assert not r["rules"]["D5 beats matched random (95% lo > 0)"] and not r["adopted"]
    assert s["adaptive"]["mean_llm_calls"] > s["adaptive"]["mean_extra_searches"] + 1


def _s0b_data(h_add, seed=3, n=300):
    from research.mapslab import stage0 as S
    rng = np.random.default_rng(seed)
    sh, hi = [], []
    for b in (3000, 4000):
        for i in range(n):
            base, cov = rng.uniform(0, .7), bool(i % 2)
            for t in (1, 3):
                for k in range(3):
                    common = {"block": b, "id": f"q{b}_{i}", "t": t, "gold_covered": cov, "pred_words": 2}
                    s = base + (.03 if t == 3 and not cov else 0) + rng.normal(0, .02)
                    sh.append({**common, "reader": S.SHOWN[k], "view": "shown", "f1": float(np.clip(s, 0, 1))})
                    hi.append({**common, "reader": S.HIDDEN[k], "view": "hidden",
                               "f1": float(np.clip(s + h_add + rng.normal(0, .02), 0, 1))})
    return pd.DataFrame(sh), pd.DataFrame(hi)


def test_stage0b_rules():
    from research.mapslab import stage0 as S
    r, md = S.analyse(*_s0b_data(.03))
    assert r["S0B"]["verdict"] == "ADOPT hiding" and r["S0B"]["view_for_0f"] == "hidden"
    assert r["S0B"]["covered_at_t1_agree_with_step15_pct"] == 100.0
    r, _ = S.analyse(*_s0b_data(-.03))
    assert r["S0B"]["verdict"] == "REJECT hiding" and r["S0B"]["view_for_0f"] == "shown"
    r, _ = S.analyse(*_s0b_data(0.0))
    assert r["S0B"]["verdict"] == "NOT ADOPTED"


def test_stage0f_rules():
    from research.mapslab import stage0 as S
    sh, hi = _s0b_data(.01)
    def real(add, seed=9):
        rng = np.random.default_rng(seed)
        r = sh[sh.reader == S.SHOWN[0]].copy()
        r["reader"] = S.REALPOOL[0]
        r["f1"] = np.clip(r.f1 + add + rng.normal(0, .02, len(r)), 0, 1)
        return r
    r, md = S.analyse_f(sh, hi, real(.04))
    assert r["S0F"]["control"] == "hidden" and r["S0F"]["verdict"].startswith("CONTRIBUTION")
    r, _ = S.analyse_f(sh, hi, real(.0))
    assert r["S0F"]["verdict"] == "NOT A CONTRIBUTION"


def test_stage0c_rules():
    from research.mapslab import stage0 as S
    sh, _ = _s0b_data(0)
    rng = np.random.default_rng(4)
    g = sh.copy(); g["reader"] = g.reader.map(dict(zip(S.SHOWN, S.GRPO15))); g["f1"] = np.clip(g.f1 - .04, 0, 1)
    both = pd.concat([sh, g], ignore_index=True)
    def dapo(add):
        d = g[g.reader == S.GRPO15[0]].copy(); d["reader"] = S.DAPO[0]
        d["f1"] = np.clip(d.f1 + add + rng.normal(0, .01, len(d)), 0, 1)
        return d
    r, md = S.analyse_c(both, dapo(.035))
    assert r["S0C"]["verdict"].startswith("STARVED")
    r, _ = S.analyse_c(both, dapo(.0))
    assert r["S0C"]["verdict"] == "SFT beats GRPO STANDS"
    r, _ = S.analyse_c(both, dapo(.015))
    assert r["S0C"]["verdict"] == "UNRESOLVED"


def test_stage0e_rules():
    from research.mapslab import stage0 as S
    rng = np.random.default_rng(2)
    rows = []
    for dsn, g_add in (("musique", .05), ("2wiki", -.03)):
        for b in (0, 500):
            for i in range(250):
                base = rng.uniform(0, .6)
                for st, q_add in (("pools_grpo", .05), ("pools_base", 0)):
                    for rd, r_add in (("1.5B_sft_s0", 0), ("1.5B_grpo_s0", g_add)):
                        for t in (1, 3):
                            rows.append({"dataset": dsn, "block": b, "id": f"{dsn}{b}_{i}", "set": st, "reader": rd, "t": t,
                                         "gold_covered": True, "f1": float(np.clip(base + q_add + r_add + rng.normal(0, .02), 0, 1))})
    r, md = S.analyse_e(pd.DataFrame(rows))
    assert "reader ranking REVERSES" in r["S0E"]["musique"]["verdict"]
    assert r["S0E"]["2wiki"]["verdict"] == "HotpotQA rankings hold"


def test_stage0d_rules():
    from research.mapslab import stage0 as S
    rng = np.random.default_rng(8)
    def rows(set_, add):
        out = []
        for b in (3000, 4000):
            for i in range(300):
                base = (i * 7919 % 1000) / 1600
                for t in (1, 3):
                    out.append({"block": b, "id": f"q{b}_{i}", "set": set_, "reader": "1.5B_sft_s0", "t": t, "view": "shown",
                                "gold_covered": True, "f1": float(np.clip(base + add + rng.normal(0, .01), 0, 1))})
        return pd.DataFrame(out)
    g = rows("pools_grpo", .03)
    r, md = S.analyse_d(g, rows("pools_qsft", 0))
    assert r["S0D"]["verdict"].startswith("KEEP")
    r, _ = S.analyse_d(g, rows("pools_qsft", .03))
    assert r["S0D"]["verdict"].startswith("DROP")
