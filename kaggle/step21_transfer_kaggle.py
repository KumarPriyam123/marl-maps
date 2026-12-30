# =============================================================================
# MARL-MAPS · STEP 21 — MuSiQue and 2WikiMultihopQA, zero-shot (Stage 0e; research/PREREG_stage0.md)
#
# No training. 1,000 dev questions from each dataset (random sample, seed 0), 2 blocks of 500, each block's corpus =
# the paragraphs given with its questions. Original query agent (adapters/step6b/query) vs untrained query agent;
# SFT seed 0 (adapters/step11_sft) vs GRPO seed 0 (adapters/step6a) reader; queries shown; t = 1 and t = 3.
# Step 15 orchestration (top-3 unseen, duplicate guard 0.92 with one retry, greedy). MuSiQue scores take the max
# over the gold answer and its aliases (f1/em); f1_main/em_main use the gold answer only.
# Analysis: research/mapslab/stage0.py (section S0E).
#
# Kaggle: GPU T4 (one used) | Internet ON. Also runs on Colab (GPU runtime): outputs go to the current folder,
# and each finished block is checkpointed there (re-running skips finished blocks in the same session).
# Smoke: SMOKE = True (12 questions of the first block of each dataset) -> checks PASS -> full (about 2.5-3.5 h).
# Output: step21_transfer_{eval,traj}.csv, _summary.json.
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
import re, json, time, string, collections, random
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP21_SMOKE", "1") == "1"   # the CLI runner rewrites this line for the full run
RUN_TAG = "step21_transfer"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ADAPTERS = {"query": "adapters/step6b/query", "sft_s0": "adapters/step11_sft", "grpo_s0": "adapters/step6a"}
QUERY_AGENTS = {"pools_grpo": "query", "pools_base": None}
READERS = {"1.5B_sft_s0": "sft_s0", "1.5B_grpo_s0": "grpo_s0"}
VIEWS = ("shown",)
READ_TS = (1, 3)
DATASETS = {"musique": ("dgslibisey/MuSiQue", "validation"), "2wiki": ("framolfese/2WikiMultihopQA", "validation")}
N_PER_DATASET, BLOCK_SIZE = 1000, 500
BLOCKS = [0] if SMOKE else [0, 500]
N_EVAL = 12 if SMOKE else BLOCK_SIZE
TOP_K, SEARCH_DEPTH, MAX_ROUNDS = 3, 20, 3
DUP_QUERY_SIM = 0.92
MAX_PASSAGE_WORDS = 250
GEN_BATCH, READ_BATCH = 16, 8
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
print("SMOKE =", SMOKE, "| datasets:", list(DATASETS), "| blocks:", BLOCKS, "| questions per block:", N_EVAL)


# %% CELL 3 — dev questions in the HotpotQA layout ==============================
from datasets import load_dataset

def load_questions(name):
    repo, split = DATASETS[name]
    ds = load_dataset(repo, split=split)
    if name == "musique" and "answerable" in ds.column_names:
        ds = ds.filter(lambda ex: bool(ex["answerable"]))
    order = np.random.default_rng(0).permutation(len(ds))[:N_PER_DATASET]
    rows = []
    for i in order.tolist():
        ex = ds[int(i)]
        if name == "musique":
            paras = [{"title": str(p["title"]), "text": str(p["paragraph_text"]).strip()} for p in ex["paragraphs"]]
            gold = sorted({str(p["title"]) for p in ex["paragraphs"] if p["is_supporting"]})
            aliases = [str(a) for a in (ex.get("answer_aliases") or [])]
            qtype = str(ex["id"]).split("__")[0]
        else:
            ctx = ex["context"]
            paras = [{"title": str(t), "text": " ".join(str(x) for x in list(sn)).strip()}
                     for t, sn in zip(list(ctx["title"]), list(ctx["sentences"]))]
            gold = sorted({str(t) for t in list(ex["supporting_facts"]["title"])})
            aliases, qtype = [], str(ex["type"])
        rows.append({"id": str(ex["id"]), "question": str(ex["question"]), "answer": str(ex["answer"]),
                     "aliases": aliases, "qtype": qtype, "gold_titles": gold, "paras": [p for p in paras if p["text"]]})
    return rows

QUESTIONS = {name: load_questions(name) for name in DATASETS}
for name, rows in QUESTIONS.items():
    print(name, len(rows), "questions | example:", rows[0]["question"][:80], "->", rows[0]["answer"])

def build_block(name, start):
    rows = QUESTIONS[name][start:start + BLOCK_SIZE]
    passages, keys = [], set()
    for q in rows:
        for p in q["paras"]:
            if (p["title"], p["text"]) not in keys:
                keys.add((p["title"], p["text"])); passages.append(dict(p))
    return passages, [{k: v for k, v in q.items() if k != "paras"} for q in rows[:N_EVAL]]


# %% CELL 4 — retriever + adapters from GitHub =================================
import base64, requests, torch
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

# Inputs come from the public repo with no token. GITHUB_TOKEN is only used to push results (CELL 9);
# a CLI run has no secret attached and leaves its results in the notebook Output.
token = None                                          # no push from this script (download the Output)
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
for name in ADAPTERS:
    if name != "query":
        model.load_adapter(f"{OUT}/adapters/{name}", adapter_name=name)
model.eval()

@torch.no_grad()
def generate(prompts, adapter, max_new):
    """Greedy batch generation with one adapter active (None = untrained base)."""
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.0,
                             pad_token_id=tok.pad_token_id)
        if AMP:
            torch.cuda.synchronize()
        dt = time.time() - t0
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_in = enc["attention_mask"].sum(1).tolist()
    n_out = [int((g != tok.pad_token_id).sum()) for g in gen]
    return texts, n_in, n_out, dt / len(prompts)
print("model ready on", DEVICE)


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


def best(fn, p, q):
    return max(fn(p, g) for g in [q["answer"]] + list(q.get("aliases", [])))


# %% CELL 7 — per block: corpus, trajectories, reading (checkpointed) =========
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

def read_all(items, qmap, block):
    rows = []
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for reader, adapter in READERS.items():
        t0 = time.time()
        for b in range(0, len(order), READ_BATCH):
            idx = order[b:b + READ_BATCH]
            texts, n_in, n_out, lat = generate([answer_prompt(qmap[items[i]["id"]]["question"], items[i]["pool"],
                                                              items[i]["view"]) for i in idx], adapter, 24)
            for i, tx, ni, no in zip(idx, texts, n_in, n_out):
                it, q = items[i], qmap[items[i]["id"]]
                p = next((ln.strip() for ln in tx.splitlines() if ln.strip()), "")
                rows.append({"dataset": DS_NAME, "block": block, "set": it["set"], "view": it["view"], "id": it["id"],
                             "qtype": q["qtype"], "t": it["t"], "reader": reader, "gold": q["answer"],
                             "pred": p, "pred_words": len(normalize(p).split()), "em": best(em, p, q),
                             "f1": round(best(f1, p, q), 4), "em_main": em(p, q["answer"]),
                             "f1_main": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                             "n_passages": it["n_passages"], "prompt_tokens": ni,
                             "completion_tokens": no, "latency_s": round(lat, 4)})
            if (b // READ_BATCH) % 100 == 0:
                print(f"  block {block} {reader}: {b + len(idx)}/{len(order)} | {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)

EVAL, TRAJ, PROMPT_DIFF = [], [], []
t_run = time.time()
for DS_NAME, block in [(n, b) for n in DATASETS for b in BLOCKS]:
    ck = f"{OUT}/{TAG}_{DS_NAME}_block{block}.pkl"
    if os.path.exists(ck):
        ev, tr, pdiff = pd.read_pickle(ck)
        EVAL.append(ev); TRAJ.append(tr); PROMPT_DIFF.append(pdiff); print("loaded", ck); continue
    passages, qrows = build_block(DS_NAME, block)
    E = embed([f"{p['title']}: {p['text']}" for p in passages])
    index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
    print(f"{DS_NAME} block {block}: {len(passages)} passages | {len(qrows)} questions")
    qmap = {q["id"]: q for q in qrows}
    items, trajs = [], []
    for src, adapter in QUERY_AGENTS.items():
        t0 = time.time()
        tr, pools = collect(qrows, passages, index, adapter, src)
        tr["block"] = block; tr["dataset"] = DS_NAME
        trajs.append(tr)
        for (qid, t), (pool, cov, npas) in pools.items():
            if t in READ_TS:
                for view in VIEWS:
                    items.append({"set": src, "view": view, "id": qid, "t": t, "pool": pool,
                                  "gold_covered": cov, "n_passages": npas})
        print(f"  {src}: coverage by t " + " ".join(f"t{t}={100 * g.gold_covered.mean():.1f}"
                                                   for t, g in tr.groupby("t")) + f" | {time.time() - t0:.0f}s")
    it0 = next(i for i in items if i["t"] == max(READ_TS))
    pdiff = answer_prompt("q", it0["pool"], "shown") != answer_prompt("q", it0["pool"], "hidden")
    ev = read_all(items, qmap, block)
    tr = pd.concat(trajs, ignore_index=True)
    pd.to_pickle((ev, tr, pdiff), ck)
    EVAL.append(ev); TRAJ.append(tr); PROMPT_DIFF.append(pdiff)
    print(f"block {block} done | {time.time() - t_run:.0f}s so far")


# %% CELL 8 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True)
traj = pd.concat(TRAJ, ignore_index=True)
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapters": ADAPTERS, "datasets": DATASETS,
                    "blocks": BLOCKS, "block_size": BLOCK_SIZE, "n_eval_per_block": N_EVAL,
                    "read_ts": READ_TS, "prereg": "research/PREREG_stage0.md"}, "results": {}}
for (dsn, reader, src), d in allr.groupby(["dataset", "reader", "set"]):
    summary["results"].setdefault(dsn, {}).setdefault(reader, {})[src] = {
        int(t): round(100 * g.f1.mean(), 2) for t, g in d.groupby("t")}
summary["coverage_by_t"] = {f"{dsn}/{src}": {int(t): round(100 * g.gold_covered.mean(), 2) for t, g in d.groupby("t")}
                            for (dsn, src), d in traj.groupby(["dataset", "set"])}
key = ["dataset", "block", "set", "view", "id", "t"]
pr = {r: d.sort_values(key) for r, d in allr.groupby("reader")}
n_items = len(DATASETS) * len(QUERY_AGENTS) * len(VIEWS) * len(READ_TS) * N_EVAL * len(BLOCKS)
checks = {
    "every question has 4 steps":
        bool((traj.groupby(["dataset", "block", "set", "id"]).t.count() == MAX_ROUNDS + 1).all()) and
        traj.groupby(["dataset", "block", "set", "id"]).ngroups == len(DATASETS) * len(QUERY_AGENTS) * N_EVAL * len(BLOCKS),
    "every reader read every item": all(len(d) == n_items for d in pr.values()),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "the two readers differ": bool((pr["1.5B_sft_s0"].pred.values != pr["1.5B_grpo_s0"].pred.values).any()),
    "the two query agents differ at t3": bool((traj[(traj.t == 3) & (traj.set == "pools_grpo")].sort_values(["dataset", "block", "id"])["query"].values
                                               != traj[(traj.t == 3) & (traj.set == "pools_base")].sort_values(["dataset", "block", "id"])["query"].values).any()),
    "gold titles found for every question": bool(traj[traj.t == 0].groupby("dataset").size().min() > 0)
                                            and all(len(q["gold_titles"]) >= 1 for rows in QUESTIONS.values() for q in rows),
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
print(f"total {time.time() - t_run:.0f}s")
print("\n----- PASTE THIS BACK -----")
print(json.dumps({k: v for k, v in summary.items() if k != "meta"} | {"checks": checks}))
print("---------------------------")
print("download with `kaggle kernels output` (or from the Colab folder), then commit results/")
