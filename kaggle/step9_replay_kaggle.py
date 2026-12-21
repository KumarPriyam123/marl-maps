# =============================================================================
# MARL-MAPS · STEP 9 — REPLAY OF QUESTIONS 800-999 (workshop plan step 2)
#
# Why did the hidden-query pilot (+8.16 F1, Step 7, questions 800-999) shrink to +1.35 on fresh
# questions (Step 8)? Two code paths differed: Step 7 rebuilt pools by replaying the logged Step 6c
# queries and read them with the model's default generation config (no repetition_penalty given, so
# Qwen's generation_config applies); Step 8 generated queries live and passed repetition_penalty=1.0.
#
#   R0  Step 7's exact pools (logged trajectory queries replayed on the original corpus), read with the
#       Step 8 reader code at repetition_penalty in R0_PENALTIES; "default" = model generation_config,
#       i.e. exactly what Step 7 did. Both readers, queries shown and hidden, t in READ_TS.
#   R1  Live trajectories with the Step 8 orchestration (trained query agent, repetition_penalty 1.0) on
#       the same questions and corpus, read like Step 8 (penalty 1.0).
# Questions 800-999 in Step 6c order; corpus = paragraphs of questions 0-999 (identical to Steps 1-7).
# Analysis: research/mapslab/replay.py (section A2). Decision rule (frozen 2026-12-21 by the panel):
# a reproducible decrease of >= 4 F1 in the hiding effect with a paired 95% CI excluding zero makes
# pipeline differences a leading explanation; a CI spanning both 0 and 4 leaves attribution unresolved.
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional (only to push results).
# Run from the CLI: research/kaggle_run.md. Smoke: SMOKE = True (12 questions) -> checks PASS -> full.
# Output: step9_replay_eval.csv, step9_replay_traj.csv, step9_replay_summary.json (copy into results/).
# Split at the "# %% CELL" markers to make notebook cells.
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
import re, json, time, string, collections
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP9_SMOKE", "1") == "1"   # the CLI runner rewrites this line for the full run
RUN_TAG = "step9_replay"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ADAPTERS = {"query": "adapters/step6b/query", "answer": "adapters/step6a"}
READERS = {"1.5B_untrained": None, "1.5B_grpo": "answer"}
VIEWS = ("shown", "hidden")
READ_TS = (1, 3)
R0_PENALTIES = ("default", 1.0, 1.1)               # "default" = no argument, as in Step 7
LOG = "results/step6c_1.5B_grpo_test_steps.csv"     # Step 7's pools_grpo source
CORPUS_QUESTIONS = 1000
N_EVAL = 12 if SMOKE else 200
TOP_K, SEARCH_DEPTH, MAX_ROUNDS = 3, 20, 3
DUP_QUERY_SIM = 0.92
MAX_PASSAGE_WORDS = 250
GEN_BATCH, READ_BATCH = 16, 8
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
print("SMOKE =", SMOKE, "| questions:", N_EVAL, "| R0 penalties:", R0_PENALTIES)


# %% CELL 3 — original corpus (identical to Steps 1-7) ==========================
from datasets import load_dataset
ds = load_dataset("parquet", data_files=PARQUET, split="train")
rows = ds.select(range(CORPUS_QUESTIONS)).to_list()
passages, keys, val = [], set(), {}
for ex in rows:
    ctx = ex["context"]
    for title, sents in zip(list(ctx["title"]), list(ctx["sentences"])):
        text = " ".join(str(s) for s in list(sents)).strip()
        if text and (str(title), text) not in keys:
            keys.add((str(title), text)); passages.append({"title": str(title), "text": text})
    val[str(ex["id"])] = {"id": str(ex["id"]), "question": str(ex["question"]), "answer": str(ex["answer"]),
                          "qtype": str(ex["type"]),
                          "gold_titles": sorted({str(t) for t in list(ex["supporting_facts"]["title"])})}
del rows, ds
print("passages:", len(passages))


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
print("adapters fetched:", list(ADAPTERS))
import io
LOGDF = pd.read_csv(io.BytesIO(fetch(LOG)), keep_default_na=False, na_values=[""])
QIDS = list(dict.fromkeys(LOGDF.id.astype(str)))[:N_EVAL]
QROWS = [val[q] for q in QIDS]
E = embed([f"{p['title']}: {p['text']}" for p in passages])
index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
print("index:", index.ntotal, "| questions:", len(QIDS))


# %% CELL 5 — model with both LoRAs; untrained = adapters disabled ============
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
model.load_adapter(f"{OUT}/adapters/answer", adapter_name="answer")
model.eval()

@torch.no_grad()
def generate(prompts, adapter, max_new, penalty=1.0):
    """Greedy batch generation with one adapter active (None = untrained base)."""
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        t0 = time.time()
        extra = {} if penalty == "default" else {"repetition_penalty": float(penalty)}
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id, **extra)
        if AMP:
            torch.cuda.synchronize()
        dt = time.time() - t0
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_in = enc["attention_mask"].sum(1).tolist()
    n_out = [int((g != tok.pad_token_id).sum()) for g in gen]
    return texts, n_in, n_out, dt / len(prompts)
print("model ready on", DEVICE, "| generation_config repetition_penalty:",
      getattr(model.generation_config, "repetition_penalty", None))


# %% CELL 6 — prompts (identical to Step 6c / Step 7) ==========================
QUERY_SYS = ("You are a retrieval query generation agent.\n"
    "Generate exactly one NEW QUERY that helps answer the QUESTION or fills gaps "
    "not covered by EXISTING QUERIES and RETRIEVED DOCUMENTS, and differs from all "
    "existing queries.\nOutput rules: keywords only; no stopwords or connectors; "
    "max 8 keywords separated by single spaces. Output only the query text.")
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

def gen_queries(states, adapter, extra=None):
    res = []
    for b in range(0, len(states), GEN_BATCH):
        sub = states[b:b + GEN_BATCH]
        texts, _, _, _ = generate(query_prompts(sub, extra[b:b + GEN_BATCH] if extra else None), adapter, 20)
        for s, tx in zip(sub, texts):
            kws = re.findall(r"[A-Za-z0-9']+", tx)
            res.append(" ".join(kws[:8]) or s["question"])
    return res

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


# %% CELL 7 — R0 replayed pools and R1 live trajectories (checkpointed) =========
def collect(qrows, passages, index, adapter, src):
    """Step 6c orchestration without judge/answer: pools at t = 0..3 for one query agent."""
    def search_unseen(qvecs, seens, k=TOP_K):
        _, idx = index.search(qvecs, SEARCH_DEPTH)
        return [[int(i) for i in ix if i >= 0 and int(i) not in seen][:k] for ix, seen in zip(idx, seens)]
    qv = embed([q["question"] for q in qrows])
    first = search_unseen(qv, [set()] * len(qrows))
    S = [{**q, "seen": set(h), "titles": {passages[i]["title"] for i in h},
          "pool": [{"query": q["question"], "chunks": [passages[i] for i in h]}], "psi": [v],
          "last": {"query": q["question"], "n_new": len(h), "dup": False}} for q, v, h in zip(qrows, qv, first)]
    traj, pools = [], {}
    for t in range(MAX_ROUNDS + 1):
        for s in S:
            cov = all(g in s["titles"] for g in s["gold_titles"])
            traj.append({"set": src, "id": s["id"], "t": t, "query": s["last"]["query"],
                         "n_new_last": s["last"]["n_new"], "dup_last": s["last"]["dup"],
                         "pool_size": len(s["seen"]), "gold_covered": cov,
                         "gold_any": any(g in s["titles"] for g in s["gold_titles"])})
            pools[(s["id"], t)] = ([dict(e) for e in s["pool"]], cov, len(s["seen"]))
        if t == MAX_ROUNDS:
            break
        nq = gen_queries(S, adapter)
        v = embed(nq)
        dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
        if any(dup):                                   # duplicate guard: one retry
            idx = [i for i, d in enumerate(dup) if d]
            retry = gen_queries([S[i] for i in idx], adapter, [nq[i] + "  (DUPLICATE - must differ)" for i in idx])
            for i, q2 in zip(idx, retry):
                nq[i] = q2
            v = embed(nq)
            dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
        hits = search_unseen(v, [s["seen"] for s in S])
        for s, q, vec, d, h in zip(S, nq, v, dup, hits):
            s["psi"].append(vec)
            s["seen"] |= set(h)
            s["titles"] |= {passages[i]["title"] for i in h}
            s["pool"].append({"query": q, "chunks": [passages[i] for i in h]})
            s["last"] = {"query": q, "n_new": len(h), "dup": d}
        print(f"    {src} t={t + 1} done")
    return pd.DataFrame(traj), pools

def read_all(items, penalty, tag):
    rows = []
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for reader, adapter in READERS.items():
        t0 = time.time()
        for b in range(0, len(order), READ_BATCH):
            idx = order[b:b + READ_BATCH]
            texts, n_in, n_out, lat = generate([answer_prompt(val[items[i]["id"]]["question"], items[i]["pool"],
                                                              items[i]["view"]) for i in idx], adapter, 24, penalty)
            for i, tx, ni, no in zip(idx, texts, n_in, n_out):
                it, q = items[i], val[items[i]["id"]]
                p = next((ln.strip() for ln in tx.splitlines() if ln.strip()), "")
                rows.append({"arm": tag, "penalty": str(penalty), "view": it["view"], "id": it["id"],
                             "qtype": q["qtype"], "t": it["t"], "reader": reader, "gold": q["answer"],
                             "pred": p, "pred_words": len(normalize(p).split()), "em": em(p, q["answer"]),
                             "f1": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                             "n_passages": it["n_passages"], "prompt_tokens": ni,
                             "completion_tokens": no, "latency_s": round(lat, 4)})
        print(f"  {tag} p={penalty} {reader}: {len(order)} items | {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)

def replay_pools():
    """Step 7 cell 5: replay the logged Step 6c queries on the original corpus."""
    out, match, traj = {}, [], []
    for qid, g in LOGDF[LOGDF.id.astype(str).isin(QIDS)].groupby("id", sort=False):
        q = val[str(qid)]
        pool, seen = [], set()
        for _, row in g.sort_values("t").iterrows():
            _, idx = index.search(embed([str(row["query"])]), SEARCH_DEPTH)
            hits = [int(i) for i in idx[0] if i >= 0 and int(i) not in seen][:TOP_K]
            seen |= set(hits)
            pool.append({"query": str(row["query"]), "chunks": [passages[i] for i in hits]})
            cov = all(tt in {passages[i]["title"] for i in seen} for tt in q["gold_titles"])
            match.append(cov == (str(row["gold_covered"]).lower() == "true"))
            out[(str(qid), int(row["t"]))] = ([dict(e) for e in pool], cov, len(seen))
            traj.append({"arm": "R0", "id": str(qid), "t": int(row["t"]), "query": str(row["query"]),
                         "gold_covered": cov, "pool_size": len(seen)})
    return out, float(np.mean(match)), pd.DataFrame(traj)

def items_from(pools):
    return [{"view": v, "id": qid, "t": t, "pool": pool, "gold_covered": cov, "n_passages": npas}
            for (qid, t), (pool, cov, npas) in pools.items() if t in READ_TS for v in VIEWS]

t_run = time.time()
EVAL, TRAJ = [], []
ck = f"{OUT}/{TAG}_R0.pkl"
if os.path.exists(ck):
    ev0, tr0, REBUILD_MATCH = pd.read_pickle(ck); print("loaded", ck)
else:
    pools0, REBUILD_MATCH, tr0 = replay_pools()
    print(f"R0 pools rebuilt; coverage matches the Step 6c log for {100 * REBUILD_MATCH:.1f}%")
    ev0 = pd.concat([read_all(items_from(pools0), p, "R0") for p in R0_PENALTIES], ignore_index=True)
    pd.to_pickle((ev0, tr0, REBUILD_MATCH), ck)
EVAL.append(ev0); TRAJ.append(tr0)
ck = f"{OUT}/{TAG}_R1.pkl"
if os.path.exists(ck):
    ev1, tr1 = pd.read_pickle(ck); print("loaded", ck)
else:
    tr1, pools1 = collect(QROWS, passages, index, "query", "pools_grpo")
    tr1["arm"] = "R1"
    ev1 = read_all(items_from(pools1), 1.0, "R1")
    pd.to_pickle((ev1, tr1), ck)
EVAL.append(ev1); TRAJ.append(tr1)
print(f"done in {time.time() - t_run:.0f}s")


# %% CELL 8 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True)
traj = pd.concat(TRAJ, ignore_index=True)
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapters": ADAPTERS,
                    "n_questions": len(QIDS), "read_ts": READ_TS, "r0_penalties": [str(p) for p in R0_PENALTIES],
                    "rebuild_match": round(REBUILD_MATCH, 4),
                    "generation_config_repetition_penalty": getattr(model.generation_config, "repetition_penalty", None)},
           "results": {}}
for (arm, pen, reader, view), d in allr.groupby(["arm", "penalty", "reader", "view"]):
    summary["results"][f"{arm}/p={pen}/{reader}/{view}"] = {
        "by_t_F1": {int(t): round(100 * g.f1.mean(), 2) for t, g in d.groupby("t")}}
summary["coverage_by_t"] = {arm: {int(t): round(100 * g.gold_covered.mean(), 2) for t, g in d.groupby("t")}
                            for arm, d in traj.groupby("arm")}
n_items = len(VIEWS) * len(READ_TS) * len(QIDS)
counts = allr.groupby(["arm", "penalty", "reader"]).size()
checks = {
    "R0 pools rebuilt faithfully (>=95%)": REBUILD_MATCH >= 0.95,
    "every reader x penalty read every item": bool((counts == n_items).all()) and len(counts) == len(READERS) * (len(R0_PENALTIES) + 1),
    "R1 has 4 steps per question": bool((tr1.groupby("id").t.count() == MAX_ROUNDS + 1).all()) and tr1.id.nunique() == len(QIDS),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "penalty changes some answers": bool(allr[allr.arm == "R0"].pivot_table(index=["view", "id", "t", "reader"], columns="penalty",
                                                                            values="pred", aggfunc="first").nunique(axis=1).gt(1).any()),
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
}
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
traj.to_csv(f"{OUT}/{TAG}_traj.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n----- PASTE THIS BACK -----")
print(json.dumps(summary))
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
    for fn in (f"{TAG}_summary.json", f"{TAG}_eval.csv", f"{TAG}_traj.csv"):
        push(f"{OUT}/{fn}", f"results/{fn}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_eval.csv, {TAG}_traj.csv, {TAG}_summary.json); download them with `kaggle kernels output`")
