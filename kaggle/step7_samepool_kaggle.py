# =============================================================================
# MARL-MAPS · STEP 7 — SAME-POOL READER TEST (research plan step 1)
#
# Question: once the supporting evidence is in the pool, does the GRPO-trained 1.5B
# answer agent lose more F1 than the untrained 1.5B as more passages are added?
# Both readers read EXACTLY the same inputs, so query-agent and question-subset
# differences are removed (the confound in Step 6c).
#
#   A. natural pools  : the Step 6c evidence pools at t = 0..3, rebuilt by replaying the
#                       logged queries, from BOTH pipelines' query agents
#                       (pools_grpo = trained query agent, pools_base = untrained).
#                       The 7B query agent's pools were already read by both readers in
#                       Step 6a (results/step6a_eval.csv), so they are not repeated here.
#   B. controlled pools: every gold (supporting) paragraph + k distractors,
#                       k in K_DISTRACTORS, nested (the k=4 distractors contain the k=2
#                       ones), one fixed random order per question, pipeline-shaped
#                       groups of 3 like the Step 6a training pools.
# Readers: Qwen2.5-1.5B-Instruct untrained (adapter off) and + Step 6a answer LoRA.
# Questions 800-999 (held out). Greedy decoding, the pipeline's answer prompt.
# Also logs prompt_tokens and per-batch latency (closes part of research Phase 5).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional (only to push results).
# Run from the CLI: research/kaggle_run.md. Smoke: SMOKE = True (10 questions) -> checks PASS -> SMOKE = False (~40-70 min).
# Output: results/step7_samepool_eval.csv + results/step7_samepool_summary.json,
#         analysed by `python -m research.mapslab.run` (section P2c).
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
import re, json, time, string, random, collections, io
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP7_SMOKE", "1") == "1"   # the CLI runner rewrites this line for the full run
# VARIANT "samepool": the Step 7 design. VARIANT "noquery": re-read only the trained query agent's
# pools twice, once as before and once with the query lines hidden (passages only), to test whether
# the query text steers the reader (Step 7 error analysis).
VARIANT = "samepool"
HIDE_QUERY_SETS = {"pools_grpo_noquery"}
RUN_TAG = f"step7_{VARIANT}"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ANSWER_ADAPTER = "adapters/step6a"
READERS = {"1.5B_untrained": None, "1.5B_grpo": "answer"}
POOL_SOURCES = {"pools_grpo": "results/step6c_1.5B_grpo_test_steps.csv",
                "pools_base": "results/step6c_1.5B_base_test_steps.csv"}
K_DISTRACTORS = (0, 2, 4, 7, 10)     # with 2 gold paragraphs: 2, 4, 6, 9, 12 passages
if VARIANT == "noquery":
    POOL_SOURCES = {"pools_grpo": POOL_SOURCES["pools_grpo"],
                    "pools_grpo_noquery": POOL_SOURCES["pools_grpo"]}
    K_DISTRACTORS = ()
N_QUESTIONS = 10 if SMOKE else 200   # questions 800-999, in Step 6c order
CORPUS_QUESTIONS = 1000
TOP_K, SEARCH_DEPTH, MAX_PASSAGE_WORDS = 3, 20, 250
BATCH = 8                            # long prompts (up to 12 passages): keep T4 memory safe
SEED = 20261219
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
print("SMOKE =", SMOKE, "| questions:", N_QUESTIONS)


# %% CELL 3 — validation corpus (identical to Steps 1-6) =======================
from datasets import load_dataset
ds = load_dataset("parquet", data_files=PARQUET, split="train")
rows = ds.select(range(CORPUS_QUESTIONS)).to_list()
passages, keys, val = [], {}, {}
for ex in rows:
    ctx = ex["context"]
    paras = []
    for title, sents in zip(list(ctx["title"]), list(ctx["sentences"])):
        text = " ".join(str(s) for s in list(sents)).strip()
        if not text:
            continue
        if (str(title), text) not in keys:
            keys[(str(title), text)] = len(passages)
            passages.append({"title": str(title), "text": text})
        paras.append(keys[(str(title), text)])
    gold_titles = sorted({str(t) for t in list(ex["supporting_facts"]["title"])})
    val[str(ex["id"])] = {
        "question": str(ex["question"]), "answer": str(ex["answer"]), "gold_titles": gold_titles,
        "gold": [i for i in paras if passages[i]["title"] in gold_titles],
        "dis": [i for i in paras if passages[i]["title"] not in gold_titles]}
del rows, ds
print("passages:", len(passages))


# %% CELL 4 — retriever, logged trajectories and adapter from GitHub ==========
import base64, requests, torch
from sentence_transformers import SentenceTransformer
from kaggle_secrets import UserSecretsClient

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")
E = embed([f"{p['title']}: {p['text']}" for p in passages])
index = faiss.IndexFlatIP(E.shape[1]); index.add(E)

def retrieve_unseen(qvec, seen, k=TOP_K):
    _, idx = index.search(qvec[None, :], SEARCH_DEPTH)
    return [int(i) for i in idx[0] if i >= 0 and int(i) not in seen][:k]

# The repo is public, so inputs come from raw.githubusercontent.com with no token. The
# GITHUB_TOKEN secret is only needed to push results back (CELL 9); a run started with the
# Kaggle CLI has no secret attached and leaves its results in the notebook Output instead.
try:
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")  # never print this
except Exception:  # noqa: BLE001 - no secret attached (CLI run)
    token = None
GH = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"} if token else {}
def fetch(path):
    r = requests.get(f"https://raw.githubusercontent.com/{REPO}/main/{path}")
    assert r.status_code == 200, f"could not fetch {path}: {r.status_code}"
    return r.content

LOGS = {src: pd.read_csv(io.BytesIO(fetch(p)), keep_default_na=False, na_values=[""])
        for src, p in POOL_SOURCES.items()}
os.makedirs(f"{OUT}/adapters/answer", exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors"):
    open(f"{OUT}/adapters/answer/{fn}", "wb").write(fetch(f"{ANSWER_ADAPTER}/{fn}"))
QIDS = list(dict.fromkeys(LOGS["pools_grpo"].id.astype(str)))[:N_QUESTIONS]
print("index:", index.ntotal, "| questions:", len(QIDS))


# %% CELL 5 — build the evidence pools =========================================
def norm_cov(x):
    return str(x).lower() == "true"

ITEMS, match = [], []
for src, log in LOGS.items():                        # A. natural pools, replayed
    for qid, g in log[log.id.astype(str).isin(QIDS)].groupby("id", sort=False):
        q = val[str(qid)]
        pool, seen = [], set()
        for _, row in g.sort_values("t").iterrows():
            hits = retrieve_unseen(embed([str(row["query"])])[0], seen)
            seen |= set(hits)
            pool.append({"query": str(row["query"]), "chunks": [passages[i] for i in hits]})
            titles = {passages[i]["title"] for i in seen}
            cov = all(t in titles for t in q["gold_titles"])
            match.append(cov == norm_cov(row["gold_covered"]))
            ITEMS.append({"set": src, "id": str(qid), "t": int(row["t"]), "k": None,
                          "pool": [dict(e) for e in pool], "gold_covered": cov,
                          "n_passages": len(seen)})
REBUILD_MATCH = float(np.mean(match))

for n, qid in enumerate(QIDS if K_DISTRACTORS else []):   # B. controlled pools
    q = val[qid]
    rng = random.Random(SEED + n)
    qv = embed([q["question"]])[0]
    extra = [i for i in retrieve_unseen(qv, set(q["gold"]) | set(q["dis"]), k=SEARCH_DEPTH)
             if passages[i]["title"] not in q["gold_titles"]]
    dis = (q["dis"] + extra)[:max(K_DISTRACTORS)]        # HotpotQA's own distractors first
    rng.shuffle(dis)
    order = q["gold"] + dis
    rng.shuffle(order)                                   # one fixed order per question
    for k in K_DISTRACTORS:
        keep = set(q["gold"]) | set(dis[:k])
        chunks = [passages[i] for i in order if i in keep]
        pool = []
        for j in range(0, len(chunks), 3):
            grp = chunks[j:j + 3]
            pool.append({"query": q["question"] if j == 0 else " ".join(grp[0]["title"].split()[:6]),
                         "chunks": grp})
        ITEMS.append({"set": "controlled", "id": qid, "t": None, "k": k, "pool": pool,
                      "gold_covered": True, "n_passages": len(chunks)})
print(f"items per reader: {len(ITEMS)} | natural-pool rebuild matches logged coverage: "
      f"{100 * REBUILD_MATCH:.1f}%")


# %% CELL 6 — model: untrained base, or + Step 6a answer LoRA ==================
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
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/answer", adapter_name="answer")
model.eval()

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

def prompt(item):
    q = val[item["id"]]["question"]
    return tok.apply_chat_template([{"role": "system", "content": ANSWER_SYS.format(pool=format_pool(item["pool"], item["set"] in HIDE_QUERY_SETS))},
                                    {"role": "user", "content": f"Question: {q}"}],
                                   tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def answer(prompts, adapter):
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=24, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        if AMP:
            torch.cuda.synchronize()
        dt = time.time() - t0
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_in = enc["attention_mask"].sum(1).tolist()
    n_out = [int((g != tok.pad_token_id).sum()) for g in gen]
    preds = [next((ln.strip() for ln in tx.splitlines() if ln.strip()), "") for tx in texts]
    return preds, n_in, n_out, dt / len(prompts)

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
print("model ready on", DEVICE)


# %% CELL 7 — read every pool with both readers (checkpointed per reader) ======
order = sorted(range(len(ITEMS)), key=lambda i: ITEMS[i]["n_passages"])   # similar lengths per batch
RES = {}
for reader, adapter in READERS.items():
    path = f"{OUT}/{TAG}_{reader}.pkl"
    if os.path.exists(path):
        RES[reader] = pd.read_pickle(path); print("loaded", path); continue
    rows, t0 = [], time.time()
    for b in range(0, len(order), BATCH):
        idx = order[b:b + BATCH]
        preds, n_in, n_out, lat = answer([prompt(ITEMS[i]) for i in idx], adapter)
        for i, p, ni, no in zip(idx, preds, n_in, n_out):
            it, gold = ITEMS[i], val[ITEMS[i]["id"]]["answer"]
            rows.append({"set": it["set"], "id": it["id"], "t": it["t"], "k": it["k"],
                         "reader": reader, "gold": gold, "pred": p,
                         "pred_words": len(normalize(p).split()),
                         "em": em(p, gold), "f1": round(f1(p, gold), 4),
                         "gold_covered": it["gold_covered"], "n_passages": it["n_passages"],
                         "prompt_tokens": ni, "completion_tokens": no, "latency_s": round(lat, 4)})
        if (b // BATCH) % 25 == 0:
            print(f"  {reader}: {b + len(idx)}/{len(order)} | {time.time() - t0:.0f}s")
    RES[reader] = pd.DataFrame(rows)
    RES[reader].to_pickle(path)
    print(f"{reader} done in {time.time() - t0:.0f}s")


# %% CELL 8 — quick view, checks, save =========================================
allr = pd.concat(RES.values(), ignore_index=True)
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapter": ANSWER_ADAPTER,
                    "n_questions": len(QIDS), "k_distractors": K_DISTRACTORS,
                    "rebuild_match": round(REBUILD_MATCH, 4)}, "results": {}}
for reader, d in allr.groupby("reader"):
    r = {}
    for src in POOL_SOURCES:
        s = d[d.set == src]
        r[src] = {"by_t_F1": {int(t): round(100 * g.f1.mean(), 2) for t, g in s.groupby("t")}}
    c = d[d.set == "controlled"]
    if len(c):
        r["controlled"] = {"by_k_F1": {int(k): round(100 * g.f1.mean(), 2) for k, g in c.groupby("k")}}
    r["mean_prompt_tokens"] = round(float(d.prompt_tokens.mean()), 1)
    summary["results"][reader] = r
checks = {
    "natural pools rebuilt faithfully (>=95%)": REBUILD_MATCH >= 0.95,
    "both readers read every item": bool(allr.groupby("reader").size().nunique() == 1),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "readers differ": bool((RES["1.5B_grpo"].sort_values(["set", "id", "t", "k"]).pred.values !=
                            RES["1.5B_untrained"].sort_values(["set", "id", "t", "k"]).pred.values).any()),
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
}
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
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
    push(f"{OUT}/{TAG}_summary.json", f"results/{TAG}_summary.json")
    push(f"{OUT}/{TAG}_eval.csv", f"results/{TAG}_eval.csv")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_eval.csv, {TAG}_summary.json); download them with `kaggle kernels output`")
