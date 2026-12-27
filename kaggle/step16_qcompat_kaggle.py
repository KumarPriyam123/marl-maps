# =============================================================================
# MARL-MAPS · STEP 16 — QUERY-READER COMPATIBILITY (closeout plan step 4; research/PREREG_closeout_steps45.md)
#
# Questions 1000-2999 (the Step 8 blocks, each with its own corpus; already used, not a confirmation set).
#   1. one trajectory per question to t = 3 from each new query-agent seed (adapters/step12_qseed1, _qseed2),
#      Step 8 orchestration (duplicate guard 0.92 with one retry, unseen-only top-3 retrieval). The t = 1 part
#      must reproduce Step 12's trajectories (checked against results/step12_qseed{1,2}_traj.csv);
#   2. every pool at t = 1 and t = 3 is read, queries shown, by the original SFT reader (adapters/step11_sft).
# Baseline (untrained query agent, same reader, same questions) = Step 11's pools_base rows; GRPO reader on the
# seed pools at t = 1 = Step 12's rows. Greedy, 24 new tokens, repetition_penalty 1.0.
# Analysis: research/mapslab/qcompat.py (section A9).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON. Smoke: SMOKE = True (16 questions of block 1000) -> checks PASS ->
# SMOKE = False (2 blocks, about 2.5-3 h on one T4). Output: step16_qcompat_eval.csv, _traj.csv, _summary.json.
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
import io, re, json, time, string, collections
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP16_SMOKE", "1") == "1"   # the CLI runner rewrites this line for the full run
RUN_TAG = "step16_qcompat"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ADAPTERS = {"qseed1": "adapters/step12_qseed1", "qseed2": "adapters/step12_qseed2", "sft": "adapters/step11_sft"}
QUERY_AGENTS = {"pools_seed1": "qseed1", "pools_seed2": "qseed2"}   # set names as in Step 12
READERS = {"1.5B_sft": "sft"}                                        # reader name as in Step 11
VIEWS = ("shown",)
READ_TS = (1, 3)
BLOCK_SIZE = 1000                                   # corpus = paragraphs of the block's 1,000 questions
BLOCKS = [1000, 2000]                               # the Step 8 / Step 12 blocks: questions 1000-2999
N_EVAL = 16 if SMOKE else BLOCK_SIZE                # questions evaluated per block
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


# %% CELL 3 — validation questions 1000-2999 =======================================
from datasets import load_dataset
ds = load_dataset("parquet", data_files=PARQUET, split="train")
assert min(BLOCKS) >= 1000 and max(BLOCKS) + BLOCK_SIZE <= 3000, "Step 16 reads questions 1000-2999 only"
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
print("adapters fetched:", list(ADAPTERS))


# %% CELL 5 — model with the LoRAs ============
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
FIRST = next(iter(ADAPTERS))
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/{FIRST}", adapter_name=FIRST)
for name in ADAPTERS:
    if name != FIRST:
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
                rows.append({"block": block, "set": it["set"], "view": it["view"], "id": it["id"],
                             "qtype": q["qtype"], "t": it["t"], "reader": reader, "gold": q["answer"],
                             "pred": p, "pred_words": len(normalize(p).split()), "em": em(p, q["answer"]),
                             "f1": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                             "n_passages": it["n_passages"], "prompt_tokens": ni,
                             "completion_tokens": no, "latency_s": round(lat, 4)})
            if (b // READ_BATCH) % 100 == 0:
                print(f"  block {block} {reader}: {b + len(idx)}/{len(order)} | {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)

EVAL, TRAJ, PROMPT_DIFF = [], [], []
t_run = time.time()
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_block{block}.pkl"
    if os.path.exists(ck):
        ev, tr, pdiff = pd.read_pickle(ck)
        EVAL.append(ev); TRAJ.append(tr); PROMPT_DIFF.append(pdiff); print("loaded", ck); continue
    passages, qrows = build_block(block)
    E = embed([f"{p['title']}: {p['text']}" for p in passages])
    index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
    print(f"block {block}: {len(passages)} passages | {len(qrows)} questions")
    qmap = {q["id"]: q for q in qrows}
    items, trajs = [], []
    for src, adapter in QUERY_AGENTS.items():
        t0 = time.time()
        tr, pools = collect(qrows, passages, index, adapter, src)
        tr["block"] = block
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
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapters": ADAPTERS,
                    "blocks": BLOCKS, "block_size": BLOCK_SIZE, "n_eval_per_block": N_EVAL,
                    "read_ts": READ_TS, "prereg": "research/PREREG_closeout_steps45.md"}, "results": {}}
for (reader, src, view), d in allr.groupby(["reader", "set", "view"]):
    summary["results"].setdefault(reader, {}).setdefault(src, {})[view] = {
        "by_t_F1": {int(t): round(100 * g.f1.mean(), 2) for t, g in d.groupby("t")}}
summary["coverage_by_t"] = {src: {int(t): round(100 * g.gold_covered.mean(), 2) for t, g in d.groupby("t")}
                            for src, d in traj.groupby("set")}
summary["mean_prompt_tokens"] = {v: round(float(d.prompt_tokens.mean()), 1) for v, d in allr.groupby("view")}
key = ["block", "set", "view", "id", "t"]
pr = {r: d.sort_values(key) for r, d in allr.groupby("reader")}
n_items = len(QUERY_AGENTS) * len(VIEWS) * len(READ_TS) * N_EVAL * len(BLOCKS)
# Step 12 reproduction: the t = 1 queries and coverage must match Step 12's own trajectories
repro = {}
for src in QUERY_AGENTS:
    k = src[-1]
    ref = pd.read_csv(io.BytesIO(fetch(f"results/step12_qseed{k}_traj.csv")), dtype={"id": str},
                      keep_default_na=False, na_values=[""])
    ref = ref[ref.block.isin(BLOCKS)].set_index(["block", "id"])
    mine = traj[(traj.set == src) & (traj.t == 1)].set_index(["block", "id"])
    j = mine.join(ref[["query", "gold_covered"]].rename(columns={"query": "q12", "gold_covered": "c12"}), how="inner")
    c12 = j.c12.astype(str).str.lower().eq("true")
    repro[src] = {"n_matched": int(len(j)), "query_identical_pct": round(100 * float((j["query"] == j.q12).mean()), 2),
                  "coverage_t1_pct": round(100 * float(j.gold_covered.mean()), 2),
                  "coverage_t1_step12_pct": round(100 * float(c12.mean()), 2)}
summary["step12_reproduction"] = repro
print("Step 12 reproduction:", repro)
checks = {
    "every question has 4 steps":
        bool((traj.groupby(["block", "set", "id"]).t.count() == MAX_ROUNDS + 1).all()) and
        traj.groupby(["block", "set", "id"]).ngroups == len(QUERY_AGENTS) * N_EVAL * len(BLOCKS),
    "every reader read every item": all(len(d) == n_items for d in pr.values()),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
    "Step 12 t1 queries reproduced (>=98% identical)": all(r["n_matched"] == N_EVAL * len(BLOCKS) and
                                                          r["query_identical_pct"] >= 98 for r in repro.values()),
    "Step 12 t1 coverage reproduced (within 0.5 points)": all(abs(r["coverage_t1_pct"] - r["coverage_t1_step12_pct"]) <= 0.5
                                                             for r in repro.values()),
    "questions 1000-2999 only": min(BLOCKS) >= 1000 and max(BLOCKS) + BLOCK_SIZE <= 3000,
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
