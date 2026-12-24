# =============================================================================
# MARL-MAPS · STEP 13 — GRPO READER LEARNING-RATE SWEEP (closeout plan step 2, 2026-12-24 panel)
#
# The SFT reader (Step 11) had its learning rate picked from {3e-5, 1e-4, 3e-4} on 300 held-out TRAIN
# questions (E1); the GRPO reader (Step 6a) ran once at 3e-5. To balance tuning, the GRPO reader gets three
# pre-specified learning rates around its original: 1e-5, 3e-5, 1e-4, chosen by the same rule (highest greedy
# E1 F1 on the same 300 questions, final checkpoint only). 3e-5 reuses the original Step 6a adapter: same
# questions, batches, pools, reward, G, KL and LoRA, so its provenance matches. 1e-5 and 1e-4 are new GRPO runs,
# identical to Step 6a except the learning rate (seeded LoRA init and sampling, torch seed 0).
# If a new learning rate wins, its reader re-reads the Step 8 fresh-question pools exactly as the SFT reader did
# (questions 1000-2999, both query agents, shown and hidden, t = 1 and 3). If 3e-5 wins, the Step 8 GRPO reads stand.
# Kill rule (panel): if SFT's lead over the tuned GRPO reader disappears, the headline becomes baseline-selection
# sensitivity. Analysis: research/mapslab/grpo_lr.py (section A7).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional (only to push results).
# Smoke: SMOKE = True (3 steps per LR, 12 questions) -> checks PASS -> full (~3.5 h training + up to 2.5 h reading).
# Output: step13_grpo_lr_summary.json, _train_log.csv, _eval.csv (only if a new LR wins), _adapter/.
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
import re, json, time, string, random, collections, shutil
import numpy as np, pandas as pd, faiss

SMOKE = os.environ.get("STEP13_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
RUN_TAG = "step13_grpo_lr"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
SEED = 0

# training: matched to Step 6a (kaggle/step6a_kaggle.py)
N_STEPS = 3 if SMOKE else 250
PROMPTS_PER_STEP = 8
MICRO_BATCH = 4
LORA_R, LORA_ALPHA = 16, 32
N_TRAIN_Q = 4000
N_E1 = 300                                   # same held-out TRAIN questions as Step 6a
N_E1_EVAL = 24 if SMOKE else N_E1
LRS = (1e-5, 3e-5, 1e-4)
ORIGINAL_LR = 3e-5                           # = adapters/step6a, reused
G = 4
KL_BETA = 0.02
TEMPERATURE = 1.0
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")

# evaluation: matched to Step 8 / Step 10
ADAPTERS = {"answer": "adapters/step6a"}     # the original GRPO reader (lr 3e-5)
VIEWS = ("shown", "hidden")
READ_TS = (1, 3)
SOURCES = ("pools_grpo", "pools_base")
TRAJ = "results/step8_fresh_traj.csv"
BLOCK_SIZE = 1000
BLOCKS = [1000] if SMOKE else [1000, 2000]
N_EVAL = 12 if SMOKE else BLOCK_SIZE
N_VALID = 6 if SMOKE else 125
TOP_K, SEARCH_DEPTH = 3, 20
MAX_PASSAGE_WORDS = 250
MAX_NEW_TOKENS = 24
READ_BATCH = 8
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
random.seed(SEED); np.random.seed(SEED)
print("SMOKE =", SMOKE, "| steps:", N_STEPS, "| LRs:", LRS, "| blocks:", BLOCKS)


# %% CELL 3 — TRAIN questions exactly as Step 6a + fresh validation blocks =====
from datasets import load_dataset

def paragraphs(ex):
    ctx = ex["context"]
    out = []
    for t, s in zip(list(ctx["title"]), list(ctx["sentences"])):
        text = " ".join(str(x) for x in list(s)).strip()
        if text:
            out.append({"title": str(t), "text": text})
    return out

tr = load_dataset("parquet", data_files=TRAIN_PARQUET, split="train")
train_rows = tr.select(range(min(20000, len(tr)))).to_list()
del tr
random.Random(SEED).shuffle(train_rows)
train_items = []
for ex in train_rows:
    gold_t = set(str(t) for t in list(ex["supporting_facts"]["title"]))
    paras = paragraphs(ex)
    gold = [p for p in paras if p["title"] in gold_t]
    dis = [p for p in paras if p["title"] not in gold_t]
    if len(gold) >= 1 and len(dis) >= 3:
        train_items.append({"id": str(ex["id"]), "question": str(ex["question"]),
                            "answer": str(ex["answer"]), "gold": gold, "dis": dis})
    if len(train_items) >= N_TRAIN_Q + N_E1:
        break
del train_rows
e1_items, train_items = train_items[:N_E1][:N_E1_EVAL], train_items[N_E1:]
print(f"train questions: {len(train_items)} | E1 held-out train questions: {len(e1_items)}")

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


# %% CELL 4 — retriever, GRPO adapter and Step 8 trajectories from GitHub ======
import base64, io, requests, torch
from sentence_transformers import SentenceTransformer
from kaggle_secrets import UserSecretsClient

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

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
TRAJDF = pd.read_csv(io.BytesIO(fetch(TRAJ)), keep_default_na=False, na_values=[""])
print("adapters fetched:", list(ADAPTERS), "| logged Step 8 trajectory rows:", len(TRAJDF))


# %% CELL 5 — model: original GRPO adapter (frozen) + a fresh GRPO LoRA ==================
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
import inspect
_fwd = inspect.signature(base.forward).parameters
KEEP_ARG = "logits_to_keep" if "logits_to_keep" in _fwd else (
    "num_logits_to_keep" if "num_logits_to_keep" in _fwd else None)
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.config.use_cache = False
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/answer", adapter_name="answer")
torch.manual_seed(SEED)
model.add_adapter("tuned", LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                    task_type="CAUSAL_LM"))
model.set_adapter("tuned")
for n, p in model.named_parameters():               # only the new LoRA trains; fp32 for stable Adam
    p.requires_grad = ".tuned." in n
    if p.requires_grad:
        p.data = p.data.float()
INIT = {k: v.detach().clone() for k, v in get_peft_model_state_dict(model, adapter_name="tuned").items()}
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable GRPO parameters:", n_train)
END = "<|im_end|>"
assert tok.convert_tokens_to_ids(END) != tok.unk_token_id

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

def prompt_text(question, pool, hide_queries=False):
    msgs = [{"role": "system", "content": ANSWER_SYS.format(pool=format_pool(pool, hide_queries))},
            {"role": "user", "content": f"Question: {question}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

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

def first_line(text):
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")

@torch.no_grad()
def generate(prompts, adapter):
    """Greedy batch generation with one adapter active (None = untrained base)."""
    model.eval()
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.0,
                             pad_token_id=tok.pad_token_id, use_cache=True)
        if AMP:
            torch.cuda.synchronize()
        dt = time.time() - t0
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    n_in = enc["attention_mask"].sum(1).tolist()
    n_out = [int((g != tok.pad_token_id).sum()) for g in gen]
    return texts, n_in, n_out, dt / len(prompts)
EOS_IDS = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
EOS_IDS.add(tok.eos_token_id)

@torch.no_grad()
def sample(prompts, n):
    """Step 6a rollout: temperature 1, top_p 1, no top_k, repetition_penalty 1.0, from the trained LoRA."""
    model.eval(); model.set_adapter("tuned")
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                             top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=n,
                             pad_token_id=tok.pad_token_id, use_cache=True)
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

def reward(completion, gold):
    pred = first_line(completion)
    return -0.1 if not pred else f1(pred, gold) + 0.5 * em(pred, gold)
print("model ready on", DEVICE)


# %% CELL 6 — training pools (identical to Step 6a) and E1 evaluation ==========
def train_pool(item, rng):
    """Pipeline-shaped pool: question + keyword-style follow-up 'queries' (Step 6a, unchanged)."""
    n = rng.choice([3, 6, 9])
    gold = [p for p in item["gold"] if rng.random() < 0.85] or []
    dis = rng.sample(item["dis"], min(len(item["dis"]), max(n - len(gold), 0)))
    chunks = gold + dis
    rng.shuffle(chunks)
    pool = []
    for i in range(0, len(chunks), 3):
        grp = chunks[i:i + 3]
        q = item["question"] if i == 0 else " ".join(grp[0]["title"].split()[:6])
        pool.append({"query": q, "chunks": grp})
    return pool

E1_POOLS = [train_pool(it, random.Random(1000 + i)) for i, it in enumerate(e1_items)]

def eval_e1(adapter):
    preds = []
    for b in range(0, len(e1_items), READ_BATCH):
        chunk = list(range(b, min(b + READ_BATCH, len(e1_items))))
        texts, *_ = generate([prompt_text(e1_items[i]["question"], E1_POOLS[i]) for i in chunk], adapter)
        preds += [first_line(t) for t in texts]
    golds = [it["answer"] for it in e1_items]
    return {"F1": round(100 * float(np.mean([f1(p, g) for p, g in zip(preds, golds)])), 2),
            "EM": round(100 * float(np.mean([em(p, g) for p, g in zip(preds, golds)])), 2),
            "words": round(float(np.mean([len(normalize(p).split()) for p in preds])), 2)}


# %% CELL 7 — GRPO at each new learning rate (same batches, same init); pick on E1
def train_grpo(lr):
    """Step 6a's GRPO loop, unchanged except the learning rate."""
    set_peft_model_state_dict(model, INIT, adapter_name="tuned")
    model.set_adapter("tuned")
    for n, p in model.named_parameters():
        p.requires_grad = ".tuned." in n
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    torch.manual_seed(SEED)
    log, t_run = [], time.time()
    for step in range(N_STEPS):
        t0 = time.time()
        rng = random.Random(SEED * 100003 + step)        # the same batch and pools as Step 6a's step
        batch = rng.sample(train_items, PROMPTS_PER_STEP)
        prompts = [prompt_text(it["question"], train_pool(it, rng)) for it in batch]
        plen, seqs, pmask = sample(prompts, G)
        comp = seqs[:, plen:]
        cmask = completion_mask(comp)
        attn = torch.cat([pmask.repeat_interleave(G, 0), cmask], dim=1)
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        R = torch.tensor([reward(tx, batch[i // G]["answer"]) for i, tx in enumerate(texts)])
        Rg = R.view(PROMPTS_PER_STEP, G)
        adv = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4)).view(-1)
        live = (Rg.std(1) > 1e-6).repeat_interleave(G)
        comp_len = comp.shape[1]
        model.train(); opt.zero_grad(set_to_none=True)
        idx = torch.nonzero(live).view(-1).tolist()
        kl_sum, n_seq = 0.0, max(len(idx), 1)
        for b in range(0, len(idx), MICRO_BATCH):
            mb = idx[b:b + MICRO_BATCH]
            s_, a_, m_ = seqs[mb], attn[mb], cmask[mb].float()
            with torch.no_grad(), model.disable_adapter():
                ref = token_logprobs(s_, a_, comp_len)
            lp = token_logprobs(s_, a_, comp_len)
            diff = ref - lp
            kl = (torch.exp(diff) - diff - 1) * m_
            ntok = m_.sum(1).clamp(min=1)
            pg = -(adv[mb].to(lp.device) * (lp * m_).sum(1) / ntok)
            loss = (pg + KL_BETA * kl.sum(1) / ntok).sum() / n_seq
            scaler.scale(loss).backward()
            kl_sum += float((kl.sum(1) / ntok).sum())
        if idx:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
        log.append({"lr": lr, "step": step, "reward_mean": float(R.mean()),
                    "f1_mean": float(np.mean([f1(first_line(tx), batch[i // G]["answer"]) for i, tx in enumerate(texts)])),
                    "live_groups": int(live.sum()) // G, "kl": kl_sum / n_seq, "sec": round(time.time() - t0, 1)})
        if step % 25 == 0 or step + 1 == N_STEPS:
            L = log[-25:]
            print(f"  lr {lr:g} step {step + 1}/{N_STEPS} | reward(last25)={np.mean([x['reward_mean'] for x in L]):.3f}"
                  f" | kl={log[-1]['kl']:.4f} | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
    return log

from safetensors.torch import save_file, load_file

def save_adapter(adir):
    """Standalone LoRA (loads with PeftModel.from_pretrained on the base model)."""
    os.makedirs(adir, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.float16).contiguous()
          for k, v in get_peft_model_state_dict(model, adapter_name="tuned").items()}
    save_file(sd, f"{adir}/adapter_model.safetensors")
    cfg = model.peft_config["tuned"]
    cfg.base_model_name_or_path = MODEL
    cfg.save_pretrained(adir)

SWEEP_FILE = f"{OUT}/{TAG}_sweep.pkl"
sweep = pd.read_pickle(SWEEP_FILE) if os.path.exists(SWEEP_FILE) else {}
TRAIN_LOG = []
for lr in LRS:
    if lr == ORIGINAL_LR:                               # reuse the original Step 6a run
        if lr not in sweep:
            sweep[lr] = {"E1": eval_e1("answer"), "log": [], "reused": "adapters/step6a"}
            pd.to_pickle(sweep, SWEEP_FILE)
        print(f"lr {lr:g} (original Step 6a): E1 {sweep[lr]['E1']}"); continue
    adir = f"{OUT}/{TAG}_adapter_lr{lr:g}"
    if lr in sweep and os.path.isdir(adir):
        print("already trained:", lr, sweep[lr]["E1"]); TRAIN_LOG += sweep[lr]["log"]; continue
    lg = train_grpo(lr)
    res = eval_e1("tuned")
    save_adapter(adir)
    sweep[lr] = {"E1": res, "log": lg}; TRAIN_LOG += lg
    pd.to_pickle(sweep, SWEEP_FILE)
    print(f"lr {lr:g}: E1 {res}")
E1_UNTRAINED = eval_e1(None)
BEST_LR = max(LRS, key=lambda lr: (sweep[lr]["E1"]["F1"], -lr))  # same rule as Step 11; ties -> the smaller step
NEW_WINS = BEST_LR != ORIGINAL_LR
print("E1 untrained:", E1_UNTRAINED, "| chosen GRPO lr:", BEST_LR, "| new run wins:", NEW_WINS)
E1_CHECK = None
if NEW_WINS:
    set_peft_model_state_dict(model, load_file(f"{OUT}/{TAG}_adapter_lr{BEST_LR:g}/adapter_model.safetensors"),
                              adapter_name="tuned")
    E1_CHECK = eval_e1("tuned")                         # the reloaded adapter must reproduce its E1
    print("reloaded chosen adapter, E1:", E1_CHECK)
    shutil.copytree(f"{OUT}/{TAG}_adapter_lr{BEST_LR:g}", f"{OUT}/{TAG}_adapter", dirs_exist_ok=True)


# %% CELL 8 — replay Step 8 pools and read them (checkpointed per block) =======
READERS = {"1.5B_grpo_tuned": "tuned", "1.5B_untrained": None, "1.5B_grpo": "answer"}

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
    adapter = READERS[reader]
    rows = []
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for b in range(0, len(order), READ_BATCH):
        idx = order[b:b + READ_BATCH]
        texts, n_in, n_out, lat = generate([prompt_text(val[items[i]["id"]]["question"], items[i]["pool"],
                                                        items[i]["view"] == "hidden") for i in idx], adapter)
        for i, tx, ni, no in zip(idx, texts, n_in, n_out):
            it, q = items[i], val[items[i]["id"]]
            p = first_line(tx)
            rows.append({"block": block, "set": it["set"], "view": it["view"], "id": it["id"], "qtype": q["qtype"],
                         "t": it["t"], "reader": reader, "gold": q["answer"], "pred": p,
                         "pred_words": len(normalize(p).split()), "em": em(p, q["answer"]),
                         "f1": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                         "n_passages": it["n_passages"], "prompt_tokens": ni, "completion_tokens": no,
                         "latency_s": round(lat, 4)})
    return rows

t_run = time.time()
EVAL, MATCH = [], []
for block in (BLOCKS if NEW_WINS else []):              # nothing to re-read if the original rate wins
    ck = f"{OUT}/{TAG}_lr{BEST_LR:g}_block{block}.pkl"
    if os.path.exists(ck):
        ev, m = pd.read_pickle(ck); EVAL.append(ev); MATCH += m; print("loaded", ck); continue
    passages, val = build_block(block)
    items, m = replay_block(block, passages, val)
    print(f"block {block}: {len(items)} items | coverage matches Step 8 log {100 * np.mean(m):.1f}%")
    rows = read(items, val, block, "1.5B_grpo_tuned")
    vitems = [it for it in items if it["valid"] and it["t"] == 1]
    rows += read(vitems, val, block, "1.5B_untrained") + read(vitems, val, block, "1.5B_grpo")
    ev = pd.DataFrame(rows)
    pd.to_pickle((ev, m), ck)
    EVAL.append(ev); MATCH += m
    print(f"block {block} done | {time.time() - t_run:.0f}s so far")
REBUILD_MATCH = float(np.mean(MATCH)) if MATCH else None


# %% CELL 9 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True) if EVAL else pd.DataFrame()
TL = pd.DataFrame(TRAIN_LOG)
NEW_LRS = [lr for lr in LRS if lr != ORIGINAL_LR]
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "n_steps": N_STEPS,
                    "prompts_per_step": PROMPTS_PER_STEP, "G": G, "kl_beta": KL_BETA, "lora": [LORA_R, LORA_ALPHA],
                    "lrs": list(LRS), "original_lr_reused": ORIGINAL_LR, "chosen_lr": BEST_LR, "new_run_wins": NEW_WINS,
                    "n_train_q": len(train_items), "n_e1": len(e1_items), "blocks": BLOCKS if NEW_WINS else [],
                    "read_ts": READ_TS, "rebuild_match": REBUILD_MATCH},
           "E1": {"untrained": E1_UNTRAINED, "grpo": {f"{lr:g}": sweep[lr]["E1"] for lr in LRS},
                  "grpo_chosen_reloaded": E1_CHECK},
           "train": {f"{lr:g}": {"reward_first25": round(float(TL[TL.lr == lr].reward_mean.head(25).mean()), 4),
                                 "reward_last25": round(float(TL[TL.lr == lr].reward_mean.tail(25).mean()), 4),
                                 "live_group_rate": round(float(TL[TL.lr == lr].live_groups.mean() / PROMPTS_PER_STEP), 4),
                                 "kl_last25": round(float(TL[TL.lr == lr].kl.tail(25).mean()), 5),
                                 "sec_per_step": round(float(TL[TL.lr == lr].sec.mean()), 2)} for lr in NEW_LRS},
           "results": {}}
if len(allr):
    for (reader, src, view, t), d in allr.groupby(["reader", "set", "view", "t"]):
        summary["results"][f"{reader}/{src}/{view}/t{t}"] = {"F1": round(100 * d.f1.mean(), 2), "EM": round(100 * d.em.mean(), 2),
                                                             "words": round(float(d.pred_words.mean()), 2), "n": int(len(d))}
n_tuned = len(SOURCES) * len(VIEWS) * len(READ_TS) * N_EVAL * len(BLOCKS)
checks = {
    "GRPO trained every step at each new LR": all(int((TL.lr == lr).sum()) == N_STEPS for lr in NEW_LRS),
    "no NaN in training log": bool(np.isfinite(TL[["reward_mean", "kl"]].values).all()),
    "original adapter reproduces its Step 11 E1 (67.93 ±0.5)": SMOKE or abs(sweep[ORIGINAL_LR]["E1"]["F1"] - 67.93) <= 0.5,
}
if NEW_WINS:
    checks.update({
        "reloaded adapter reproduces its E1 (±0.5)": abs(E1_CHECK["F1"] - sweep[BEST_LR]["E1"]["F1"]) <= 0.5,
        "pools rebuilt faithfully (>=95%)": REBUILD_MATCH >= 0.95,
        "tuned reader read every item": int((allr.reader == "1.5B_grpo_tuned").sum()) == n_tuned,
        "validation readers read the subset": int((allr.reader == "1.5B_grpo").sum()) == int((allr.reader == "1.5B_untrained").sum()) > 0,
        "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
        "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
    })
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
if len(allr):
    allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
TL.to_csv(f"{OUT}/{TAG}_train_log.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"eval {time.time() - t_run:.0f}s")
print("\n----- PASTE THIS BACK -----")
print(json.dumps(summary))
print("---------------------------")


# %% CELL 10 — push to GitHub ==================================================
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
    for fn in (f"{TAG}_summary.json", f"{TAG}_eval.csv", f"{TAG}_train_log.csv"):
        if os.path.exists(f"{OUT}/{fn}"):
            push(f"{OUT}/{fn}", f"results/{fn}")
    for fn in (os.listdir(f"{OUT}/{TAG}_adapter") if NEW_WINS else []):
        push(f"{OUT}/{TAG}_adapter/{fn}", f"adapters/{TAG}/{fn}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_eval.csv, {TAG}_train_log.csv, {TAG}_summary.json, {TAG}_adapter/); "
          "download them with `kaggle kernels output`")
