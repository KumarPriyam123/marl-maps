# =============================================================================
# MARL-MAPS · STEP 17 — ADAPTIVE SYSTEM EVALUATION (closeout plan step 5; research/PREREG_closeout_steps45.md)
#
# Questions 3000-4999 (first read by Step 15; each block with its own corpus), original query agent (seed 0),
# original SFT reader (adapters/step11_sft), untrained 1.5B judge, frozen legacy 3-feature stop policy
# (results/step17_legacy3_policy.json, fetched from main). Two parts:
#   A. batched: one trajectory per question to t = 3 (Step 8 orchestration); at every t = 0..3 the judge's verdict
#      and confidence and the SFT reader's answer, with per-call tokens and amortised GPU time. Fixed t1, fixed t3,
#      the adaptive policy and matched random allocation are scored exactly on these logs (research/mapslab/
#      adaptive.py, section A10). Must reproduce Step 15 (queries, and SFT seed-0 answers at t1/t3).
#   B. live timing: the first N_LIVE questions of each block run end to end one question at a time (batch 1,
#      nothing reused between systems) as fixed t1, fixed t3 and adaptive, in rotating order; wall-clock seconds
#      per question include retrieval, query generation, judge calls and the reader.
# Greedy, repetition_penalty 1.0; reader 24 new tokens, query 20, judge 8 (Step 6c settings).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON. Smoke: SMOKE = True (16 questions of block 3000, 4 live) -> checks
# PASS -> SMOKE = False (2 blocks, about 2.5-3.5 h on one T4). Output: step17_adaptive_steps.csv, _live.csv,
# _traj.csv, _summary.json. Split at the "# %% CELL" markers to make notebook cells.
# =============================================================================


# %% CELL 1 — installs (once per fresh session) ===============================
import subprocess, sys
pkgs = ["peft", "faiss-cpu", "sentence-transformers", "datasets"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
print("installed:", pkgs, "| removed: torchao")


# %% CELL 2 — config ===========================================================
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import io, re, math, json, time, string, collections
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP17_SMOKE", "1") == "1"   # the CLI runner rewrites this line for the full run
RUN_TAG = "step17_adaptive"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ADAPTERS = {"query": "adapters/step6b/query", "sft": "adapters/step11_sft"}
POLICY_PATH = "results/step17_legacy3_policy.json"   # frozen before this run (see the pre-registration)
SRC = "pools_grpo"                                   # set name as in Step 15
BLOCK_SIZE = 1000                                   # corpus = paragraphs of the block's 1,000 questions
BLOCKS = [3000, 4000]                               # pre-registered: questions 3000-4999
N_EVAL = 16 if SMOKE else BLOCK_SIZE                # questions evaluated per block
N_LIVE = 4 if SMOKE else 100                        # live-timed questions per block (the first N_LIVE)
if SMOKE:
    BLOCKS = BLOCKS[:1]
TOP_K, SEARCH_DEPTH, MAX_ROUNDS = 3, 20, 3
DUP_QUERY_SIM = 0.92
MAX_PASSAGE_WORDS = 250
GEN_BATCH, READ_BATCH = 16, 8
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
print("SMOKE =", SMOKE, "| blocks:", BLOCKS, "| questions per block:", N_EVAL)


# %% CELL 3 — validation questions 3000-4999 =======================================
from datasets import load_dataset
ds = load_dataset("parquet", data_files=PARQUET, split="train")
assert min(BLOCKS) >= 3000, "Step 17 reads questions 3000-4999 only"
assert max(BLOCKS) + BLOCK_SIZE <= len(ds), f"validation split has only {len(ds)} questions"

def build_block(start):
    rows = ds.select(range(start, start + BLOCK_SIZE)).to_list()
    passages, keys, qrows = [], set(), []
    for ex in rows:
        ctx = ex["context"]
        for title, sents in zip(list(ctx["title"]), list(ctx["sentences"])):
            text = " ".join(str(s) for s in list(sents)).strip()
            if text and (str(title), text) not in keys:
                keys.add((str(title), text)); passages.append({"title": str(title), "text": text})
        qrows.append({"id": str(ex["id"]), "question": str(ex["question"]), "answer": str(ex["answer"]),
                      "qtype": str(ex["type"]),
                      "gold_titles": sorted({str(t) for t in list(ex["supporting_facts"]["title"])})})
    return passages, qrows[:N_EVAL]


# %% CELL 4 — retriever + adapters from GitHub =================================
import base64, requests, torch
from sentence_transformers import SentenceTransformer
from kaggle_secrets import UserSecretsClient

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

# Inputs come from the public repo with no token. GITHUB_TOKEN is only used to push results (CELL 9);
# a CLI run has no secret attached and leaves its results in the notebook Output.
try:
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")  # never print this
except Exception:  # noqa: BLE001 - no secret attached (CLI run)
    token = None
GH = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"} if token else {}
def fetch(path):
    r = requests.get(f"https://raw.githubusercontent.com/{REPO}/main/{path}")
    assert r.status_code == 200, f"could not fetch {path}: {r.status_code}"
    return r.content
for name, path in ADAPTERS.items():
    os.makedirs(f"{OUT}/adapters/{name}", exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        open(f"{OUT}/adapters/{name}/{fn}", "wb").write(fetch(f"{path}/{fn}"))
POLICY = json.loads(fetch(POLICY_PATH))
assert POLICY["features"] == ["t", "conf_logit", "n_new_last"], POLICY["features"]
print("adapters fetched:", list(ADAPTERS), "| policy theta", POLICY["theta"])


# %% CELL 5 — model with both LoRAs; judge = adapters disabled ============
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from contextlib import nullcontext

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = torch.float16 if AMP else torch.float32
try:
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT)
except TypeError:
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=DT)
base.to(DEVICE)
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/query", adapter_name="query")
for name in ADAPTERS:
    if name != "query":
        model.load_adapter(f"{OUT}/adapters/{name}", adapter_name=name)
model.eval()

SUFF_ID = tok.encode("Sufficient", add_special_tokens=False)[0]
INSUF_ID = tok.encode("Insufficient", add_special_tokens=False)[0]
assert SUFF_ID != INSUF_ID

@torch.no_grad()
def generate(prompts, adapter, max_new, scores=False):
    """Greedy batch generation with one adapter active (None = untrained base). Returns texts, prompt and
    completion token counts, GPU seconds per prompt (batch time / batch size) and, if asked, the step scores."""
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        if AMP:
            torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.0, output_scores=scores,
                             return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        if AMP:
            torch.cuda.synchronize()
        dt = time.time() - t0
    gen = out.sequences[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_in = enc["attention_mask"].sum(1).tolist()
    n_out = [int((g != tok.pad_token_id).sum()) for g in gen]
    return texts, n_in, n_out, dt / len(prompts), gen, (out.scores if scores else None)
print("model ready on", DEVICE)


# %% CELL 6 — prompts (identical to Step 6c / Step 15) ==========================
QUERY_SYS = ("You are a retrieval query generation agent.\n"
    "Generate exactly one NEW QUERY that helps answer the QUESTION or fills gaps "
    "not covered by EXISTING QUERIES and RETRIEVED DOCUMENTS, and differs from all "
    "existing queries.\nOutput rules: keywords only; no stopwords or connectors; "
    "max 8 keywords separated by single spaces. Output only the query text.")
JUDGE_SYS = ("Determine whether the EXISTING QUERIES and RETRIEVED DOCUMENTS provide "
    "sufficient information to answer the QUESTION correctly. Output only one of: "
    "'Sufficient Information' or 'Insufficient Information'. No explanations.")
ANSWER_SYS = ("Answer the question based on the given document. Output only the final "
    "answer with no explanations or additional text.\nQuery Pool:\n{pool}")

def clip(text, n=MAX_PASSAGE_WORDS):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."

def format_pool(pool, hide_queries=False):
    lines = []
    for qi, e in enumerate(pool):
        if not hide_queries:
            lines.append(f"Query {qi}: {e['query']}")
        lines.append(f"Retrieved Chunks for Query {qi}:")
        for ci, c in enumerate(e["chunks"], 1):
            lines.append(f"({ci}) Title: {c['title']}; Content: {clip(c['text'])}")
    return "\n".join(lines)

def chat(system, user):
    return tok.apply_chat_template([{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)

def query_prompts(states, extra=None):
    out = []
    for i, s in enumerate(states):
        pool = s["pool"] + ([{"query": extra[i], "chunks": []}] if extra and extra[i] else [])
        out.append(chat(QUERY_SYS, f"Question: {s['question']}\nQuery Pool:\n{format_pool(pool)}"))
    return out

def gen_queries(states, adapter, extra=None, batch=GEN_BATCH):
    """Returns (queries, per-state cost dicts)."""
    res, cost = [], []
    for b in range(0, len(states), batch):
        sub = states[b:b + batch]
        texts, n_in, n_out, lat, _, _ = generate(query_prompts(sub, extra[b:b + batch] if extra else None), adapter, 20)
        for s, tx, ni, no in zip(sub, texts, n_in, n_out):
            kws = re.findall(r"[A-Za-z0-9']+", tx)
            res.append(" ".join(kws[:8]) or s["question"])
            cost.append({"tok": ni + no, "sec": lat})
    return res, cost

def judge(states, batch=GEN_BATCH):
    """Untrained 1.5B judge (Step 6c prompt and parsing): verdict, confidence P(Sufficient), cost."""
    res = []
    for b in range(0, len(states), batch):
        sub = states[b:b + batch]
        texts, n_in, n_out, lat, gen, sc = generate([chat(JUDGE_SYS, f"Question: {s['question']}\nQuery Pool:\n"
                                                          f"{format_pool(s['pool'])}") for s in sub], None, 8, scores=True)
        for i, tx in enumerate(texts):
            t = tx.lower()
            verdict = False if "insufficient" in t else (True if "sufficient" in t else None)
            conf = None
            for j in range(min(3, gen.shape[1])):
                if int(gen[i, j]) in (SUFF_ID, INSUF_ID):
                    lp = torch.log_softmax(sc[j][i].float(), -1)
                    d = float(lp[SUFF_ID] - lp[INSUF_ID])
                    conf = 1 / (1 + math.exp(-max(min(d, 50), -50)))
                    break
            res.append({"judge_raw": tx.strip(), "verdict": verdict, "conf": conf,
                        "judge_tok": n_in[i] + n_out[i], "judge_sec": lat})
    return res

def stop_prob(t, conf, n_new_last):
    """Frozen legacy policy; conf missing -> 0.5, as in scripts/step4_policy.py."""
    c = min(max(0.5 if conf is None else conf, 1e-6), 1 - 1e-6)
    x = np.array([t, math.log(c / (1 - c)), n_new_last], dtype=float)
    z = float(((x - np.array(POLICY["mean"])) / np.array(POLICY["scale"])) @ np.array(POLICY["coef"]) + POLICY["intercept"])
    return 1 / (1 + math.exp(-z))

def answer_prompt(question, pool, view):
    return chat(ANSWER_SYS.format(pool=format_pool(pool, view == "hidden")), f"Question: {question}")

def normalize(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def em(p, g): return float(normalize(p) == normalize(g))

def f1(p, g):
    pt, gt = normalize(p).split(), normalize(g).split()
    if not pt or not gt:
        return float(pt == gt)
    common = collections.Counter(pt) & collections.Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(pt), n / len(gt)
    return 2 * pr * rc / (pr + rc)


# %% CELL 7 — per block: trajectories, judge and reader at every t, live timing (checkpointed) ==========
def search_unseen(index, qvecs, seens, k=TOP_K):
    _, idx = index.search(qvecs, SEARCH_DEPTH)
    return [[int(i) for i in ix if i >= 0 and int(i) not in seen][:k] for ix, seen in zip(idx, seens)]

def start(qrows, passages, index):
    """t = 0: retrieve with the question itself."""
    t0 = time.time()
    qv = embed([q["question"] for q in qrows])
    first = search_unseen(index, qv, [set()] * len(qrows))
    sec = (time.time() - t0) / len(qrows)
    return [{**q, "seen": set(h), "titles": {passages[i]["title"] for i in h},
             "pool": [{"query": q["question"], "chunks": [passages[i] for i in h]}], "psi": [v],
             "last": {"query": q["question"], "n_new": len(h), "dup": False},
             "cost": {"query_tok": 0, "query_sec": 0.0, "retr_sec": sec}} for q, v, h in zip(qrows, qv, first)]

def advance(S, passages, index, batch=GEN_BATCH):
    """One extra search for every state (Step 8 orchestration: duplicate guard 0.92 with one retry)."""
    nq, cost = gen_queries(S, "query", batch=batch)
    t0 = time.time()
    v = embed(nq)
    dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
    retr = time.time() - t0
    if any(dup):
        idx = [i for i, d in enumerate(dup) if d]
        retry, c2 = gen_queries([S[i] for i in idx], "query",
                                [nq[i] + "  (DUPLICATE - must differ)" for i in idx], batch=batch)
        for i, q2, c in zip(idx, retry, c2):
            nq[i] = q2
            cost[i] = {"tok": cost[i]["tok"] + c["tok"], "sec": cost[i]["sec"] + c["sec"]}
        t0 = time.time()
        v = embed(nq)
        dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
        retr += time.time() - t0
    t0 = time.time()
    hits = search_unseen(index, v, [s["seen"] for s in S])
    retr = (retr + time.time() - t0) / len(S)
    for s, q, vec, d, h, c in zip(S, nq, v, dup, hits, cost):
        s["psi"].append(vec)
        s["seen"] |= set(h)
        s["titles"] |= {passages[i]["title"] for i in h}
        s["pool"].append({"query": q, "chunks": [passages[i] for i in h]})
        s["last"] = {"query": q, "n_new": len(h), "dup": d}
        s["cost"] = {"query_tok": c["tok"], "query_sec": c["sec"], "retr_sec": retr}

def read(items, qmap):
    """SFT reader, batches of READ_BATCH sorted by pool size (as Step 15)."""
    out = {}
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for b in range(0, len(order), READ_BATCH):
        idx = order[b:b + READ_BATCH]
        texts, n_in, n_out, lat, _, _ = generate([answer_prompt(qmap[items[i]["id"]]["question"], items[i]["pool"], "shown")
                                                  for i in idx], "sft", 24)
        for i, tx, ni, no in zip(idx, texts, n_in, n_out):
            p = next((ln.strip() for ln in tx.splitlines() if ln.strip()), "")
            out[(items[i]["id"], items[i]["t"])] = {"pred": p, "read_tok": ni + no, "read_prompt_tokens": ni,
                                                    "read_sec": round(lat, 4)}
    return out

def batched_block(qrows, passages, index, block):
    S = start(qrows, passages, index)
    rows, pools = [], {}
    for t in range(MAX_ROUNDS + 1):
        for s in S:
            cov = all(g in s["titles"] for g in s["gold_titles"])
            pools[(s["id"], t)] = [dict(e) for e in s["pool"]]
            rows.append({"block": block, "set": SRC, "id": s["id"], "qtype": s["qtype"], "t": t,
                         "gold": s["answer"], "query": s["last"]["query"], "n_new_last": s["last"]["n_new"],
                         "dup_last": s["last"]["dup"], "pool_size": len(s["seen"]), "gold_covered": cov,
                         "gold_any": any(g in s["titles"] for g in s["gold_titles"]), **s["cost"]})
        jd = judge(S)
        for r, j in zip(rows[-len(S):], jd):
            r.update(j)
        if t < MAX_ROUNDS:
            advance(S, passages, index)
            print(f"    t={t + 1} done")
    qmap = {q["id"]: q for q in qrows}
    mk = lambda ts: [{"id": r["id"], "t": r["t"], "pool": pools[(r["id"], r["t"])], "n_passages": r["pool_size"]}
                     for t in ts for r in rows if r["t"] == t]
    ans = read(mk((1, 3)), qmap)            # the Step 15 reading pass, same items and batches
    ans.update(read(mk((0, 2)), qmap))
    for r in rows:
        a = ans[(r["id"], r["t"])]
        r.update(a, em=em(a["pred"], r["gold"]), f1=round(f1(a["pred"], r["gold"]), 4),
                 pred_words=len(normalize(a["pred"]).split()))
        r["p_stop"] = round(stop_prob(r["t"], r["conf"], r["n_new_last"]), 6)
    return pd.DataFrame(rows)

def live_one(q, passages, index, system):
    """One question end to end, batch 1, nothing reused from other systems."""
    if AMP:
        torch.cuda.synchronize()
    t0 = time.time()
    S = start([q], passages, index)
    t, calls, toks = 0, 0, 0
    while True:
        if (system == "fixed_t1" and t == 1) or (system == "fixed_t3" and t == MAX_ROUNDS):
            break
        if system == "adaptive":
            if t == MAX_ROUNDS:
                break
            j = judge(S, batch=1)[0]
            calls += 1
            toks += j["judge_tok"]
            if stop_prob(t, j["conf"], S[0]["last"]["n_new"]) >= POLICY["theta"]:
                break
        advance(S, passages, index, batch=1)
        toks += S[0]["cost"]["query_tok"]
        t += 1
    texts, n_in, n_out, _, _, _ = generate([answer_prompt(q["question"], S[0]["pool"], "shown")], "sft", 24)
    if AMP:
        torch.cuda.synchronize()
    sec = time.time() - t0
    p = next((ln.strip() for ln in texts[0].splitlines() if ln.strip()), "")
    return {"system": system, "id": q["id"], "t": t, "judge_calls": calls, "llm_calls": calls + t + 1,
            "tokens": toks + n_in[0] + n_out[0], "pred": p, "em": em(p, q["answer"]),
            "f1": round(f1(p, q["answer"]), 4), "seconds": round(sec, 4)}

SYSTEMS = ("fixed_t1", "fixed_t3", "adaptive")
STEPS, LIVE = [], []
t_run = time.time()
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_block{block}.pkl"
    if os.path.exists(ck):
        st, lv = pd.read_pickle(ck)
        STEPS.append(st); LIVE.append(lv); print("loaded", ck); continue
    passages, qrows = build_block(block)
    E = embed([f"{p['title']}: {p['text']}" for p in passages])
    index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
    print(f"block {block}: {len(passages)} passages | {len(qrows)} questions")
    st = batched_block(qrows, passages, index, block)
    print(f"  batched part done | {time.time() - t_run:.0f}s so far")
    for q in qrows[N_LIVE:N_LIVE + 3]:             # warm-up, not recorded
        live_one(q, passages, index, "adaptive")
    lv = []
    for i, q in enumerate(qrows[:N_LIVE]):
        for k in range(len(SYSTEMS)):              # rotating order across questions
            r = live_one(q, passages, index, SYSTEMS[(i + k) % len(SYSTEMS)])
            r.update(block=block, position=k)
            lv.append(r)
    lv = pd.DataFrame(lv)
    print(f"  live part done | {time.time() - t_run:.0f}s so far")
    pd.to_pickle((st, lv), ck)
    STEPS.append(st); LIVE.append(lv)


# %% CELL 8 — quick view, checks, save =========================================
steps = pd.concat(STEPS, ignore_index=True)
live = pd.concat(LIVE, ignore_index=True)
traj = steps[["set", "id", "t", "query", "n_new_last", "dup_last", "pool_size", "gold_covered", "gold_any", "block"]]
first_stop = (steps.assign(stop=(steps.p_stop >= POLICY["theta"]) | (steps.t == MAX_ROUNDS))
              .query("stop").sort_values(["block", "id", "t"]).groupby(["block", "id"]).head(1))
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapters": ADAPTERS, "policy": POLICY,
                    "blocks": BLOCKS, "block_size": BLOCK_SIZE, "n_eval_per_block": N_EVAL, "n_live_per_block": N_LIVE,
                    "prereg": "research/PREREG_closeout_steps45.md"},
           "F1_by_t": {int(t): round(100 * g.f1.mean(), 2) for t, g in steps.groupby("t")},
           "coverage_by_t": {int(t): round(100 * g.gold_covered.mean(), 2) for t, g in steps.groupby("t")},
           "adaptive_offline": {"F1": round(100 * first_stop.f1.mean(), 2), "EM": round(100 * first_stop.em.mean(), 2),
                                "mean_extra_searches": round(float(first_stop.t.mean()), 3),
                                "stop_t_counts": {int(k): int(v) for k, v in first_stop.t.value_counts().sort_index().items()}},
           "judge_said_sufficient_pct": round(100 * float((steps.verdict == True).mean()), 2),  # noqa: E712
           "live_mean_seconds": {s: round(float(g.seconds.mean()), 3) for s, g in live.groupby("system")},
           "live_F1": {s: round(100 * float(g.f1.mean()), 2) for s, g in live.groupby("system")}}
off = first_stop.set_index(["block", "id"]).t
la = live[live.system == "adaptive"].set_index(["block", "id"]).t
agree = float((la == off.reindex(la.index)).mean())
summary["live_adaptive_matches_offline_pct"] = round(100 * agree, 2)

# Step 15 reproduction: the same trajectories and (full run) the same SFT seed-0 answers at t1/t3
r15t = pd.read_csv(io.BytesIO(fetch("results/step15_confirm_traj.csv")), dtype={"id": str},
                   keep_default_na=False, na_values=[""])
j = traj.merge(r15t[["block", "id", "t", "query"]].rename(columns={"query": "q15"}), on=["block", "id", "t"])
q_ident = float((j["query"] == j.q15).mean())
r15e = pd.read_csv(io.BytesIO(fetch("results/step15_confirm_eval.csv")), dtype={"id": str},
                   keep_default_na=False, na_values=[""])
r15e = r15e[r15e.reader == "1.5B_sft_s0"][["block", "id", "t", "pred"]].rename(columns={"pred": "p15"})
k = steps[steps.t.isin((1, 3))].merge(r15e, on=["block", "id", "t"])
p_ident = float((k.pred == k.p15).mean())
summary["step15_reproduction"] = {"n_traj_rows": int(len(j)), "query_identical_pct": round(100 * q_ident, 2),
                                  "n_answers": int(len(k)), "sft_answer_identical_pct": round(100 * p_ident, 2)}
print("Step 15 reproduction:", summary["step15_reproduction"])
checks = {
    "every question has 4 steps": bool((steps.groupby(["block", "id"]).t.count() == MAX_ROUNDS + 1).all())
                                  and steps.groupby(["block", "id"]).ngroups == N_EVAL * len(BLOCKS),
    "judge parseable (>=90%)": steps.verdict.notna().mean() >= 0.90,
    "judge confidence captured (>=80%)": steps.conf.notna().mean() >= 0.80,
    "no empty answers (<5%)": (steps.pred.str.strip() == "").mean() < 0.05,
    "no prompt truncated (<32k tokens)": bool(steps.read_prompt_tokens.max() < 32000),
    "Step 15 queries reproduced (>=98% identical)": len(j) == len(traj) and q_ident >= 0.98,
    "Step 15 SFT answers reproduced (>=98%, full run only)": SMOKE or (len(k) == 2 * N_EVAL * len(BLOCKS) and p_ident >= 0.98),
    "live runs complete": len(live) == len(SYSTEMS) * N_LIVE * len(BLOCKS) and live.seconds.gt(0).all(),
    "live adaptive decisions match offline (>=90%)": agree >= 0.90,
    "questions 3000-4999 only": min(BLOCKS) >= 3000,
}
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
steps.to_csv(f"{OUT}/{TAG}_steps.csv", index=False)
live.to_csv(f"{OUT}/{TAG}_live.csv", index=False)
traj.to_csv(f"{OUT}/{TAG}_traj.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"total {time.time() - t_run:.0f}s")
print("\n----- PASTE THIS BACK -----")
print(json.dumps({k: v for k, v in summary.items() if k != "meta"} | {"checks": checks}))
print("---------------------------")


# %% CELL 9 — push to GitHub ===================================================
def push(local, remote):
    url = f"https://api.github.com/repos/{REPO}/contents/{remote}"
    old = requests.get(url, headers=GH)
    body = {"message": f"{TAG}: {remote}",
            "content": base64.b64encode(open(local, "rb").read()).decode()}
    if old.status_code == 200:
        body["sha"] = old.json()["sha"]
    r = requests.put(url, headers=GH, json=body)
    print(remote, "->", r.status_code)
    assert r.status_code in (200, 201), r.text[:300]

if token:
    for fn in (f"{TAG}_summary.json", f"{TAG}_steps.csv", f"{TAG}_live.csv", f"{TAG}_traj.csv"):
        push(f"{OUT}/{fn}", f"results/{fn}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_steps.csv, {TAG}_live.csv, {TAG}_traj.csv, {TAG}_summary.json); download them with `kaggle kernels output`")
