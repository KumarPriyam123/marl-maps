# =============================================================================
# MARL-MAPS · STEP 12 — QUERY-AGENT SEED REPLICATION (workshop plan step 5)
#
# Is the GRPO query agent's gain stable across training seeds? Retrains the Step 6b query agent with a new
# training seed (TRAIN_SEED, 1 or 2; seed 0 = the original adapters/step6b/query). Everything that selects
# data stays frozen: the same 2,000 TRAIN questions and TRAIN corpus (shuffle seed 1, as in 6b), the same
# starting states, prompt, reward, GRPO settings (200 steps x 8 prompts x G 8, lr 3e-5, KL 0.04, LoRA r 16).
# The training seed changes only optimisation and rollout randomness: per-step batch order, sampling, LoRA init.
#
# During training: query-only coverage on E1 (200 held-out TRAIN questions) at every 50-step checkpoint.
# After training, on the Step 8 fresh questions (1000-2999, each block's own corpus), Step 8 orchestration:
#   - the new query agent writes one extra query (t = 1, duplicate guard 0.92 with one retry);
#   - the t1 pool is read with queries shown by the untrained reader (fixed base reader, primary) and the
#     Step 6a GRPO reader (secondary).
#   - validation: the original seed-0 query agent re-runs t1 on N_VALID questions per block, which must
#     reproduce its Step 8 queries and coverage.
# Baseline (untrained query agent) and seed 0 come from results/step8_fresh_{traj,eval}.csv.
# Decoding as Step 8: greedy, repetition_penalty 1.0. Analysis: research/mapslab/qseed.py (section A5).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional. One kernel per seed (they can
# run side by side). Smoke: SMOKE = True (4 steps, 16 questions) -> checks PASS -> full (~3 h per seed).
# Output: step12_qseed{S}_eval.csv, _traj.csv, _train_log.csv, _ckpt_e1.csv, _summary.json, _adapter/.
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
import re, json, time, string, random, collections, inspect
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP12_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
TRAIN_SEED = int(os.environ.get("STEP12_SEED", "1"))  # the CLI runner rewrites this line: 1 or 2
assert TRAIN_SEED in (1, 2), "seed 0 is the original Step 6b adapter"
RUN_TAG = f"step12_qseed{TRAIN_SEED}"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
DATA_SEED = 1                                        # Step 6b shuffled TRAIN with SEED + 1 = 1: frozen

# GRPO: identical to Step 6b
N_STEPS = 4 if SMOKE else 200
PROMPTS_PER_STEP = 8
G = 8
MICRO_BATCH = 8
LR = 3e-5
KL_BETA = 0.04
MAX_NEW_TOKENS = 20
TEMPERATURE = 1.0
LORA_R, LORA_ALPHA = 16, 32
CKPT_EVERY = 2 if SMOKE else 25
E1_EVERY = 2 if SMOKE else 50
DUP_SIM = 0.92
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")
N_TRAIN_Q = 2000
N_E1 = 200                                           # same split as 6b's full run
N_E1_EVAL = 24 if SMOKE else N_E1

# fresh-question evaluation: identical to Step 8
ADAPTERS = {"query0": "adapters/step6b/query", "answer": "adapters/step6a"}
TRAJ8 = "results/step8_fresh_traj.csv"
BLOCK_SIZE = 1000
BLOCKS = [1000] if SMOKE else [1000, 2000]
N_EVAL = 16 if SMOKE else BLOCK_SIZE
N_VALID = 16 if SMOKE else 96                      # whole GEN_BATCHes, so batches match Step 8
TOP_K, SEARCH_DEPTH = 3, 20
DUP_QUERY_SIM = 0.92
MAX_PASSAGE_WORDS = 250
GEN_BATCH, READ_BATCH = 16, 8
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
CKPT = f"{OUT}/{TAG}_ckpt.pt"
print("SMOKE =", SMOKE, "| TRAIN_SEED =", TRAIN_SEED, "| steps:", N_STEPS, "| blocks:", BLOCKS)


# %% CELL 3 — TRAIN questions/corpus exactly as Step 6b + fresh validation blocks
from datasets import load_dataset

def paragraphs(ex):
    ctx = ex["context"]
    out = []
    for t, s in zip(list(ctx["title"]), list(ctx["sentences"])):
        text = " ".join(str(x) for x in list(s)).strip()
        if text:
            out.append({"title": str(t), "text": text})
    return out

def build_corpus(rows):
    ps, keys = [], set()
    for ex in rows:
        for p in paragraphs(ex):
            k = (p["title"], p["text"])
            if k not in keys:
                keys.add(k); ps.append(p)
    return ps

tr = load_dataset("parquet", data_files=TRAIN_PARQUET, split="train")
train_rows = tr.select(range(min(20000, len(tr)))).to_list()
del tr
random.Random(DATA_SEED).shuffle(train_rows)
train_rows = train_rows[:N_TRAIN_Q + N_E1]
train_passages = build_corpus(train_rows)
train_qs = [{"id": str(ex["id"]), "question": str(ex["question"]), "answer": str(ex["answer"]),
             "gold_titles": sorted(set(str(t) for t in list(ex["supporting_facts"]["title"])))}
            for ex in train_rows]
del train_rows
print(f"train corpus: {len(train_passages)} | train questions: {len(train_qs)}")

ds = load_dataset("parquet", data_files=PARQUET, split="train")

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


# %% CELL 4 — retrievers, starting states, adapters, Step 8 log ===============
import base64, io, requests, torch
from sentence_transformers import SentenceTransformer
from kaggle_secrets import UserSecretsClient

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

def make_index(ps):
    e = embed([f"{p['title']}: {p['text']}" for p in ps])
    ix = faiss.IndexFlatIP(e.shape[1]); ix.add(e)
    return ix

TRAIN_IX = make_index(train_passages)

def retrieve_unseen_batch(queries, seens, k=TOP_K):
    _, idx = TRAIN_IX.search(embed(queries), SEARCH_DEPTH)
    return [[int(i) for i in row if i >= 0 and int(i) not in seen][:k] for row, seen in zip(idx, seens)]

def make_state(item):
    hits = retrieve_unseen_batch([item["question"]], [set()])[0]
    titles = {train_passages[i]["title"] for i in hits}
    return {**item, "seen": set(hits), "pool": [{"query": item["question"], "chunks": [train_passages[i] for i in hits]}],
            "missing": [t for t in item["gold_titles"] if t not in titles]}

all_train_states = [make_state(q) for q in train_qs]
e1_states = [s for s in all_train_states[:N_E1] if s["missing"]][:N_E1_EVAL]
train_states = [s for s in all_train_states[N_E1:] if s["missing"]]
print(f"train states with missing gold: {len(train_states)} | E1 states: {len(e1_states)}")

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
TRAJDF = pd.read_csv(io.BytesIO(fetch(TRAJ8)), keep_default_na=False, na_values=[""], dtype={"id": str})
print("adapters fetched:", list(ADAPTERS), "| Step 8 trajectory rows:", len(TRAJDF))


# %% CELL 5 — model: new trainable query LoRA + frozen seed-0 query + answer ===
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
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
_fwd = inspect.signature(base.forward).parameters
KEEP_ARG = "logits_to_keep" if "logits_to_keep" in _fwd else (
    "num_logits_to_keep" if "num_logits_to_keep" in _fwd else None)
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.config.use_cache = False
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/query0", adapter_name="query0")
model.load_adapter(f"{OUT}/adapters/answer", adapter_name="answer")
torch.manual_seed(TRAIN_SEED)                        # LoRA init depends on the training seed
model.add_adapter("qnew", LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                     task_type="CAUSAL_LM"))

def use(adapter):
    """Activate one adapter (None = untrained base); only the new query LoRA ever trains."""
    if adapter is not None:
        model.set_adapter(adapter)
    for n, p in model.named_parameters():
        p.requires_grad = ".qnew." in n and "lora_" in n

use("qnew")
QUERY_PARAMS = [p for p in model.parameters() if p.requires_grad]
for p in QUERY_PARAMS:
    p.data = p.data.float()
print("trainable query-LoRA tensors:", len(QUERY_PARAMS), "| params:", sum(p.numel() for p in QUERY_PARAMS))
EOS_IDS = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
EOS_IDS.add(tok.eos_token_id)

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

def format_pool(pool):
    lines = []
    for qi, e in enumerate(pool):
        lines.append(f"Query {qi}: {e['query']}")
        lines.append(f"Retrieved Chunks for Query {qi}:")
        for ci, c in enumerate(e["chunks"], 1):
            lines.append(f"({ci}) Title: {c['title']}; Content: {clip(c['text'])}")
    return "\n".join(lines)

def chat(system, user):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)

def query_prompt(st, extra=None):
    pool = st["pool"] + ([{"query": extra, "chunks": []}] if extra else [])
    return chat(QUERY_SYS, f"Question: {st['question']}\nQuery Pool:\n{format_pool(pool)}")

def answer_prompt(question, pool):
    return chat(ANSWER_SYS.format(pool=format_pool(pool)), f"Question: {question}")

def clean_query(text):
    kws = re.findall(r"[A-Za-z0-9']+", text)
    return " ".join(kws[:8]), bool(kws)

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

@torch.no_grad()
def generate(prompts, adapter, sample=False, n=1, max_new=MAX_NEW_TOKENS):
    model.eval()
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=sample,
                             temperature=TEMPERATURE if sample else None,
                             top_p=1.0 if sample else None, top_k=0 if sample else None,
                             repetition_penalty=1.0, num_return_sequences=n,
                             pad_token_id=tok.pad_token_id, use_cache=True)
    use("qnew")
    return enc["input_ids"].shape[1], out, enc["attention_mask"]

def completion_mask(comp):
    m = torch.ones_like(comp)
    for i in range(comp.shape[0]):
        for j, t in enumerate(comp[i].tolist()):
            if t in EOS_IDS:
                m[i, j + 1:] = 0
                break
    return m

def token_logprobs(seq, attn, comp_len):
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    kw = {KEEP_ARG: comp_len + 1} if KEEP_ARG else {}
    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        logits = model(input_ids=seq, attention_mask=attn, position_ids=pos, **kw).logits
    logits = logits[:, -(comp_len + 1):-1, :].float()
    return torch.log_softmax(logits, -1).gather(-1, seq[:, -comp_len:].unsqueeze(-1)).squeeze(-1)

def query_rewards(states, queries_raw):
    """Step 6b's retrieval process reward, unchanged."""
    qs, ok = zip(*[clean_query(q) for q in queries_raw])
    qv = embed([q or "empty" for q in qs])
    qq = embed([st["question"] for st in states])
    hits = retrieve_unseen_batch([q or "empty" for q in qs], [st["seen"] for st in states])
    out = []
    for st, q, good, h, v, u in zip(states, qs, ok, hits, qv, qq):
        new_titles = {train_passages[i]["title"] for i in h}
        gain = sum(t in new_titles for t in st["missing"]) / len(st["missing"]) if st["missing"] else 0.0
        dup = float(v @ u) >= DUP_SIM
        out.append({"query": q, "hits": h, "gain": gain, "dup": dup,
                    "reward": gain - 0.2 * dup - 0.2 * (not good)})
    return out

def e1_coverage(adapter):
    """Query-only check on held-out TRAIN states: share fully covered after one greedy query."""
    cov, gain = [], []
    for b in range(0, len(e1_states), GEN_BATCH):
        chunk = e1_states[b:b + GEN_BATCH]
        plen, out, _ = generate([query_prompt(st) for st in chunk], adapter)
        raw = [tok.decode(s[plen:], skip_special_tokens=True) for s in out]
        for st, r in zip(chunk, query_rewards(chunk, raw)):
            new_titles = {train_passages[i]["title"] for i in r["hits"]}
            cov.append(all(t in new_titles for t in st["missing"])); gain.append(r["gain"])
    return {"covered_pct": round(100 * float(np.mean(cov)), 2), "gain": round(float(np.mean(gain)), 4)}
print("device:", DEVICE, "| logits arg:", KEEP_ARG)


# %% CELL 6 — GRPO training of the new query agent (checkpointed) =============
opt = torch.optim.AdamW(QUERY_PARAMS, lr=LR, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=AMP)
CFG = {"smoke": SMOKE, "train_seed": TRAIN_SEED, "data_seed": DATA_SEED, "n_train_q": N_TRAIN_Q,
       "prompts": PROMPTS_PER_STEP, "G": G, "lr": LR, "kl_beta": KL_BETA, "lora": [LORA_R, LORA_ALPHA]}
log, ck_e1, start_step = [], [], 0
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    if ck.get("cfg") != CFG:
        print("IGNORING checkpoint from a different configuration:", ck.get("cfg"))
    else:
        set_peft_model_state_dict(model, ck["lora"], adapter_name="qnew")
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        log, ck_e1, start_step = ck["log"], ck["ck_e1"], ck["step"]
        torch.set_rng_state(ck["torch_rng"])
        if AMP and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"resuming from step {start_step}")
if start_step == 0:
    ck_e1 = [{"step": 0, "adapter": "untrained", **e1_coverage(None)},
             {"step": "seed0", "adapter": "query0", **e1_coverage("query0")}]
    print("E1 untrained / seed 0:", ck_e1)

def save_ckpt(step):
    torch.save({"lora": get_peft_model_state_dict(model, adapter_name="qnew"), "opt": opt.state_dict(),
                "scaler": scaler.state_dict(), "log": log, "ck_e1": ck_e1, "step": step, "cfg": CFG,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if AMP else None}, CKPT)

t_run = time.time()
for step in range(start_step, N_STEPS):
    t0 = time.time()
    rng = random.Random(TRAIN_SEED * 100003 + step)   # batch order depends on the training seed
    batch = rng.sample(train_states, PROMPTS_PER_STEP)
    plen, seqs, pmask = generate([query_prompt(st) for st in batch], "qnew", sample=True, n=G)
    comp = seqs[:, plen:]
    cmask = completion_mask(comp)
    attn = torch.cat([pmask.repeat_interleave(G, 0), cmask], dim=1)
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    rs = query_rewards([batch[i // G] for i in range(len(texts))], texts)
    R = torch.tensor([r["reward"] for r in rs])
    Rg = R.view(PROMPTS_PER_STEP, G)
    adv = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4)).view(-1)
    live = (Rg.std(1) > 1e-6).repeat_interleave(G)
    comp_len = comp.shape[1]

    model.train()
    opt.zero_grad(set_to_none=True)
    idx = torch.nonzero(live).view(-1).tolist()
    kl_sum, n_seq = 0.0, max(len(idx), 1)
    for b in range(0, len(idx), MICRO_BATCH):
        mb = idx[b:b + MICRO_BATCH]
        s, a, m = seqs[mb], attn[mb], cmask[mb].float()
        with torch.no_grad(), model.disable_adapter():
            ref = token_logprobs(s, a, comp_len)
        lp = token_logprobs(s, a, comp_len)
        diff = ref - lp
        kl = (torch.exp(diff) - diff - 1) * m
        ntok = m.sum(1).clamp(min=1)
        pg = -(adv[mb].to(lp.device) * (lp * m).sum(1) / ntok)
        loss = (pg + KL_BETA * kl.sum(1) / ntok).sum() / n_seq
        scaler.scale(loss).backward()
        kl_sum += float((kl.sum(1) / ntok).sum())
    if idx:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(QUERY_PARAMS, 1.0)
        scaler.step(opt); scaler.update()
    log.append({"step": step, "reward_mean": float(R.mean()), "gain_mean": float(np.mean([r["gain"] for r in rs])),
                "dup_pct": 100 * float(np.mean([r["dup"] for r in rs])), "live_groups": int(live.sum()) // G,
                "kl": kl_sum / n_seq, "comp_tokens": float(cmask.sum(1).float().mean()),
                "sec": round(time.time() - t0, 1)})
    if (step + 1) % E1_EVERY == 0 or step + 1 == N_STEPS:
        ck_e1.append({"step": step + 1, "adapter": "qnew", **e1_coverage("qnew")})
        print("  E1 checkpoint:", ck_e1[-1])
    if (step + 1) % CKPT_EVERY == 0 or step + 1 == N_STEPS:
        save_ckpt(step + 1)
    if step % 5 == 0 or step + 1 == N_STEPS:
        L = log[-25:]
        print(f"  step {step + 1}/{N_STEPS} | reward(last25)={np.mean([x['reward_mean'] for x in L]):.3f}"
              f" | gain(last25)={np.mean([x['gain_mean'] for x in L]):.3f}"
              f" | live={np.mean([x['live_groups'] for x in L]):.1f}/{PROMPTS_PER_STEP}"
              f" | kl={log[-1]['kl']:.4f} | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
from safetensors.torch import save_file
os.makedirs(f"{OUT}/{TAG}_adapter", exist_ok=True)      # standalone LoRA, loads with PeftModel.from_pretrained
save_file({kk: v.detach().to("cpu", torch.float16).contiguous()
           for kk, v in get_peft_model_state_dict(model, adapter_name="qnew").items()},
          f"{OUT}/{TAG}_adapter/adapter_model.safetensors")
model.peft_config["qnew"].base_model_name_or_path = MODEL
model.peft_config["qnew"].save_pretrained(f"{OUT}/{TAG}_adapter")
print("training done")


# %% CELL 7 — fresh questions: one extra query (Step 8 orchestration) + reading
READERS = {"1.5B_untrained": None, "1.5B_grpo": "answer"}

def t1_pools(qrows, passages, index, adapter):
    """Step 8 collect(), stopped after the first extra query (t = 1)."""
    def search_unseen(qvecs, seens, k=TOP_K):
        _, idx = index.search(qvecs, SEARCH_DEPTH)
        return [[int(i) for i in ix if i >= 0 and int(i) not in seen][:k] for ix, seen in zip(idx, seens)]
    def gen(states, extra=None):
        res = []
        for b in range(0, len(states), GEN_BATCH):
            sub = states[b:b + GEN_BATCH]
            ex = extra[b:b + GEN_BATCH] if extra else [None] * len(sub)
            plen, out, _ = generate([query_prompt(s, e) for s, e in zip(sub, ex)], adapter)
            for s, o in zip(sub, out):
                kws = re.findall(r"[A-Za-z0-9']+", tok.decode(o[plen:], skip_special_tokens=True))
                res.append(" ".join(kws[:8]) or s["question"])
        return res
    qv = embed([q["question"] for q in qrows])
    first = search_unseen(qv, [set()] * len(qrows))
    S = [{**q, "seen": set(h), "titles": {passages[i]["title"] for i in h},
          "pool": [{"query": q["question"], "chunks": [passages[i] for i in h]}], "psi": [v]}
         for q, v, h in zip(qrows, qv, first)]
    cov0 = [all(g in s["titles"] for g in s["gold_titles"]) for s in S]
    nq = gen(S)
    v = embed(nq)
    dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
    if any(dup):                                       # duplicate guard: one retry, as Step 8
        idx = [i for i, d in enumerate(dup) if d]
        retry = gen([S[i] for i in idx], [nq[i] + "  (DUPLICATE - must differ)" for i in idx])
        for i, q2 in zip(idx, retry):
            nq[i] = q2
        v = embed(nq)
        dup = [any(float(v[i] @ p) >= DUP_QUERY_SIM for p in s["psi"]) for i, s in enumerate(S)]
    hits = search_unseen(v, [s["seen"] for s in S])
    rows = []
    for s, q, d, h, c0 in zip(S, nq, dup, hits, cov0):
        s["seen"] |= set(h); s["titles"] |= {passages[i]["title"] for i in h}
        s["pool"].append({"query": q, "chunks": [passages[i] for i in h]})
        rows.append({"id": s["id"], "query": q, "dup_last": d, "n_new_last": len(h), "pool_size": len(s["seen"]),
                     "gold_covered_t0": c0, "gold_covered": all(g in s["titles"] for g in s["gold_titles"])})
    return S, pd.DataFrame(rows)

def read(S, block, src):
    rows = []
    order = sorted(range(len(S)), key=lambda i: len(S[i]["seen"]))
    for reader, adapter in READERS.items():
        for b in range(0, len(order), READ_BATCH):
            idx = order[b:b + READ_BATCH]
            plen, out, att = generate([answer_prompt(S[i]["question"], S[i]["pool"]) for i in idx], adapter, max_new=24)
            for i, o, a in zip(idx, out, att):
                s = S[i]
                tx = tok.decode(o[plen:], skip_special_tokens=True)
                p = next((ln.strip() for ln in tx.splitlines() if ln.strip()), "")
                rows.append({"block": block, "set": src, "view": "shown", "id": s["id"], "qtype": s["qtype"], "t": 1,
                             "reader": reader, "gold": s["answer"], "pred": p, "pred_words": len(normalize(p).split()),
                             "em": em(p, s["answer"]), "f1": round(f1(p, s["answer"]), 4),
                             "gold_covered": all(g in s["titles"] for g in s["gold_titles"]),
                             "n_passages": len(s["seen"]), "prompt_tokens": int(a.sum())})
    return rows

SRC = f"pools_seed{TRAIN_SEED}"
t_run = time.time()
EVAL, TRAJ, VALID = [], [], []
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_block{block}.pkl"
    if os.path.exists(ck):
        ev, tj, va = pd.read_pickle(ck); EVAL.append(ev); TRAJ.append(tj); VALID.append(va)
        print("loaded", ck); continue
    passages, qrows = build_block(block)
    index = make_index(passages)
    S, tj = t1_pools(qrows, passages, index, "qnew")
    tj["block"], tj["set"] = block, SRC
    ev = pd.DataFrame(read(S, block, SRC))
    _, va = t1_pools(qrows[:N_VALID], passages, index, "query0")     # seed-0 reproduction check
    log8 = TRAJDF[(TRAJDF.block == block) & (TRAJDF.set == "pools_grpo") & (TRAJDF.t == 1)].set_index("id")
    va = va.join(log8[["query", "gold_covered"]], on="id", rsuffix="_s8")
    va["block"] = block
    pd.to_pickle((ev, tj, va), ck)
    EVAL.append(ev); TRAJ.append(tj); VALID.append(va)
    print(f"block {block}: coverage t0 {100 * tj.gold_covered_t0.mean():.1f}% -> t1 {100 * tj.gold_covered.mean():.1f}% "
          f"| {time.time() - t_run:.0f}s")


# %% CELL 8 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True)
traj = pd.concat(TRAJ, ignore_index=True)
valid = pd.concat(VALID, ignore_index=True)
L, CK = pd.DataFrame(log), pd.DataFrame(ck_e1)
k = max(1, min(25, len(L) // 2))
q_match = float((valid["query"] == valid["query_s8"]).mean())
c_match = float((valid.gold_covered.astype(str).str.lower() == valid.gold_covered_s8.astype(str).str.lower()).mean())
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "cfg": CFG, "model": MODEL, "blocks": BLOCKS,
                    "n_eval_per_block": N_EVAL, "n_valid_per_block": N_VALID, "n_train_states": len(train_states),
                    "seed0_query_match": round(q_match, 4), "seed0_coverage_match": round(c_match, 4)},
           "train": {"reward_first": round(float(L.reward_mean.head(k).mean()), 4),
                     "reward_last": round(float(L.reward_mean.tail(k).mean()), 4),
                     "gain_first": round(float(L.gain_mean.head(k).mean()), 4),
                     "gain_last": round(float(L.gain_mean.tail(k).mean()), 4),
                     "live_group_rate": round(float(L.live_groups.sum() / (len(L) * PROMPTS_PER_STEP)), 4),
                     "zero_signal_steps": int((L.live_groups == 0).sum()),
                     "kl_last": round(float(L.kl.tail(k).mean()), 5), "sec_per_step": round(float(L.sec.mean()), 1)},
           "e1_checkpoints": ck_e1,
           "fresh": {"coverage_t0": round(100 * traj.gold_covered_t0.mean(), 2),
                     "coverage_t1": round(100 * traj.gold_covered.mean(), 2),
                     "dup_pct": round(100 * traj.dup_last.mean(), 2),
                     "F1_t1_shown": {r: round(100 * d.f1.mean(), 2) for r, d in allr.groupby("reader")}}}
checks = {
    "training ran all steps": len(L) == N_STEPS,
    "no NaN in log": bool(np.isfinite(L[["reward_mean", "kl"]].values).all()),
    "groups carry signal (>=40% live)": L.live_groups.mean() >= 0.40 * PROMPTS_PER_STEP,
    "queries not empty": (traj["query"].str.strip() == "").mean() < 0.05,
    "seed-0 agent reproduces Step 8 queries (>=95%)": q_match >= 0.95,
    "seed-0 agent reproduces Step 8 coverage (>=95%)": c_match >= 0.95,
    "both readers read every item": int(len(allr)) == len(READERS) * N_EVAL * len(BLOCKS),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
}
checks = {a: bool(b) for a, b in checks.items()}
summary["meta"]["checks"] = checks
for a, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {a}")
allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
traj.to_csv(f"{OUT}/{TAG}_traj.csv", index=False)
valid.to_csv(f"{OUT}/{TAG}_valid.csv", index=False)
L.to_csv(f"{OUT}/{TAG}_train_log.csv", index=False)
CK.to_csv(f"{OUT}/{TAG}_ckpt_e1.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"eval {time.time() - t_run:.0f}s")
print("\n----- PASTE THIS BACK -----")
print(json.dumps(summary, default=str))
print("---------------------------")


# %% CELL 9 — push to GitHub ===================================================
def push(local, remote):
    url = f"https://api.github.com/repos/{REPO}/contents/{remote}"
    old = requests.get(url, headers=GH)
    body = {"message": f"{TAG}: {remote}", "content": base64.b64encode(open(local, "rb").read()).decode()}
    if old.status_code == 200:
        body["sha"] = old.json()["sha"]
    r = requests.put(url, headers=GH, json=body)
    print(remote, "->", r.status_code)
    assert r.status_code in (200, 201), r.text[:300]

if token:
    for kind in ("summary.json", "eval.csv", "traj.csv", "valid.csv", "train_log.csv", "ckpt_e1.csv"):
        push(f"{OUT}/{TAG}_{kind}", f"results/{TAG}_{kind}")
    for root, _, files in os.walk(f"{OUT}/{TAG}_adapter"):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), f"{OUT}/{TAG}_adapter")
            push(os.path.join(root, fn), f"adapters/{TAG}/{rel}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output; download them with `kaggle kernels output`")
