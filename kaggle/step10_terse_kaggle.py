# =============================================================================
# MARL-MAPS · STEP 10 — SHORT-ANSWER PROMPT CONTROL (workshop plan step 3)
#
# Is the answer agent's GRPO gain mostly answer format? The untrained 1.5B reader gets a frozen terse
# prompt (shortest exact answer span + three format examples from the HotpotQA TRAIN split, chosen by a
# fixed rule below), and re-reads exactly the Step 8 fresh-question pools: the logged Step 8 queries are
# replayed on each block's own corpus (questions 1000-2999), at t = 1, from both query agents, queries
# shown and hidden. GRPO stays on its trained prompt; its Step 8 answers are reused. A validation subset
# re-reads the original untrained and GRPO readers to confirm the replay reproduces Step 8.
# Decoding matched to Step 8: greedy, max 24 new tokens, repetition_penalty 1.0.
# Analysis: research/mapslab/terse.py (section A3), decision rules from the 2026-12-21 panel.
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional (only to push results).
# Run from the CLI: research/kaggle_run.md. Smoke: SMOKE = True (12 questions) -> checks PASS -> full.
# Output: step10_terse_eval.csv, step10_terse_summary.json (copy into results/).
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

SMOKE = os.environ.get("STEP10_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
RUN_TAG = "step10_terse"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
ADAPTERS = {"answer": "adapters/step6a"}
VIEWS = ("shown", "hidden")
READ_TS = (1,)
SOURCES = ("pools_grpo", "pools_base")
TRAJ = "results/step8_fresh_traj.csv"
BLOCK_SIZE = 1000
BLOCKS = [1000] if SMOKE else [1000, 2000]
N_EVAL = 12 if SMOKE else BLOCK_SIZE
N_VALID = 6 if SMOKE else 125                       # per block: re-read with the original two readers
TOP_K, SEARCH_DEPTH = 3, 20
MAX_PASSAGE_WORDS = 250
READ_BATCH = 8
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
print("SMOKE =", SMOKE, "| blocks:", BLOCKS, "| questions per block:", N_EVAL)


# %% CELL 3 — fresh blocks (as Step 8) + frozen format examples from TRAIN ======
from datasets import load_dataset
ds = load_dataset("parquet", data_files=PARQUET, split="train")

def build_block(start):
    rows = ds.select(range(start, start + BLOCK_SIZE)).to_list()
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
    return passages, val

# Frozen rule: in TRAIN order, the first bridge question, the first comparison question answered yes/no,
# and the first comparison question answered with an entity. Question and answer only (no documents).
tr = load_dataset("parquet", data_files=TRAIN_PARQUET, split="train")
EXAMPLES, need = [], ["bridge", "comparison_yesno", "comparison_entity"]
for ex in tr:
    kind = ex["type"] if ex["type"] == "bridge" else (
        "comparison_yesno" if str(ex["answer"]).lower() in ("yes", "no") else "comparison_entity")
    if kind in need:
        need.remove(kind); EXAMPLES.append((str(ex["question"]), str(ex["answer"])))
    if not need:
        break
del tr
print("format examples:", EXAMPLES)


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
TRAJDF = pd.read_csv(io.BytesIO(fetch(TRAJ)), keep_default_na=False, na_values=[""])
print("logged Step 8 trajectory rows:", len(TRAJDF))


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
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/answer", adapter_name="answer")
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

TERSE_SYS = ("Answer the question based on the given document. Output only the final answer with no "
    "explanations or additional text. Give the shortest exact answer span (usually 1-5 words): a name, "
    "date, number, or yes/no; never a full sentence.\nExamples of the answer format:\n{examples}\n"
    "Query Pool:\n{pool}")

def answer_prompt(question, pool, view, style="original"):
    pool_txt = format_pool(pool, view == "hidden")
    if style == "terse":
        ex = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in EXAMPLES)
        system = TERSE_SYS.format(examples=ex, pool=pool_txt)
    else:
        system = ANSWER_SYS.format(pool=pool_txt)
    return chat(system, f"Question: {question}")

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


# %% CELL 7 — replay Step 8 pools and read them (checkpointed per block) =======
READERS = {"1.5B_terse": (None, "terse"), "1.5B_untrained": (None, "original"), "1.5B_grpo": ("answer", "original")}

def replay_block(block, passages, val):
    E = embed([f"{p['title']}: {p['text']}" for p in passages])
    index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
    ids = list(dict.fromkeys(TRAJDF[TRAJDF.block == block].id.astype(str)))[:N_EVAL]
    items, match = [], []
    for src in SOURCES:
        lg = TRAJDF[(TRAJDF.block == block) & (TRAJDF.set == src) & TRAJDF.id.astype(str).isin(ids)]
        for qid, g in lg.groupby("id", sort=False):
            pool, seen, titles = [], set(), set()
            for _, row in g.sort_values("t").iterrows():
                _, idx = index.search(embed([str(row["query"])]), SEARCH_DEPTH)
                hits = [int(i) for i in idx[0] if i >= 0 and int(i) not in seen][:TOP_K]
                seen |= set(hits); titles |= {passages[i]["title"] for i in hits}
                pool.append({"query": str(row["query"]), "chunks": [passages[i] for i in hits]})
                cov = all(tt in titles for tt in val[str(qid)]["gold_titles"])
                match.append(cov == (str(row["gold_covered"]).lower() == "true"))
                if int(row["t"]) in READ_TS:
                    for v in VIEWS:
                        items.append({"set": src, "view": v, "id": str(qid), "t": int(row["t"]),
                                      "pool": [dict(e) for e in pool], "gold_covered": cov, "n_passages": len(seen),
                                      "valid": ids.index(str(qid)) < N_VALID})
    return items, match

def read(items, val, block, reader):
    adapter, style = READERS[reader]
    rows = []
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for b in range(0, len(order), READ_BATCH):
        idx = order[b:b + READ_BATCH]
        texts, n_in, n_out, lat = generate([answer_prompt(val[items[i]["id"]]["question"], items[i]["pool"],
                                                          items[i]["view"], style) for i in idx], adapter, 24, 1.0)
        for i, tx, ni, no in zip(idx, texts, n_in, n_out):
            it, q = items[i], val[items[i]["id"]]
            p = next((ln.strip() for ln in tx.splitlines() if ln.strip()), "")
            rows.append({"block": block, "set": it["set"], "view": it["view"], "id": it["id"], "qtype": q["qtype"],
                         "t": it["t"], "reader": reader, "gold": q["answer"], "pred": p,
                         "pred_words": len(normalize(p).split()), "em": em(p, q["answer"]),
                         "f1": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                         "n_passages": it["n_passages"], "prompt_tokens": ni, "completion_tokens": no,
                         "latency_s": round(lat, 4)})
    return rows

t_run = time.time()
EVAL, MATCH = [], []
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_block{block}.pkl"
    if os.path.exists(ck):
        ev, m = pd.read_pickle(ck); EVAL.append(ev); MATCH += m; print("loaded", ck); continue
    passages, val = build_block(block)
    items, m = replay_block(block, passages, val)
    print(f"block {block}: {len(items)} items | coverage matches Step 8 log {100 * np.mean(m):.1f}%")
    rows = read(items, val, block, "1.5B_terse")
    vitems = [it for it in items if it["valid"]]
    rows += read(vitems, val, block, "1.5B_untrained") + read(vitems, val, block, "1.5B_grpo")
    ev = pd.DataFrame(rows)
    pd.to_pickle((ev, m), ck)
    EVAL.append(ev); MATCH += m
    print(f"block {block} done | {time.time() - t_run:.0f}s so far")
REBUILD_MATCH = float(np.mean(MATCH))


# %% CELL 8 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True)
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "adapters": ADAPTERS, "blocks": BLOCKS,
                    "n_eval_per_block": N_EVAL, "n_valid_per_block": N_VALID, "read_ts": READ_TS,
                    "format_examples": EXAMPLES, "terse_system_prompt": TERSE_SYS, "rebuild_match": round(REBUILD_MATCH, 4)},
           "results": {}}
for (reader, src, view), d in allr.groupby(["reader", "set", "view"]):
    summary["results"][f"{reader}/{src}/{view}"] = {"F1": round(100 * d.f1.mean(), 2), "EM": round(100 * d.em.mean(), 2),
                                                    "words": round(float(d.pred_words.mean()), 2), "n": int(len(d))}
n_terse = len(SOURCES) * len(VIEWS) * len(READ_TS) * N_EVAL * len(BLOCKS)
checks = {
    "pools rebuilt faithfully (>=95%)": REBUILD_MATCH >= 0.95,
    "terse reader read every item": int((allr.reader == "1.5B_terse").sum()) == n_terse,
    "validation readers read the subset": int((allr.reader == "1.5B_grpo").sum()) == int((allr.reader == "1.5B_untrained").sum()) > 0,
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "terse answers shorter than original untrained": bool(
        allr[allr.reader == "1.5B_terse"].pred_words.mean() < allr[allr.reader == "1.5B_untrained"].pred_words.mean()),
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
}
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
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
    for fn in (f"{TAG}_summary.json", f"{TAG}_eval.csv"):
        push(f"{OUT}/{fn}", f"results/{fn}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_eval.csv, {TAG}_summary.json); download them with `kaggle kernels output`")
