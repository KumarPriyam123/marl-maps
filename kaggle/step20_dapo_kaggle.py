# =============================================================================
# MARL-MAPS · STEP 20 — DAPO READER (Stage 0c; research/PREREG_stage0.md, 2026-12-30 amendment)
#
# Step 6a's GRPO reader (same TRAIN questions, synthetic 3/6/9-passage pools, LoRA r16/a32 q,k,v,o, 250 steps x 8
# prompts, G 4, reward F1 + 0.5 EM, lr 3e-5, temperature 1) with the DAPO changes (Yu et al. 2025, arXiv 2503.14476):
# dynamic sampling (groups whose 4 rewards are all equal are dropped and refilled with new prompts until 8
# informative groups make the batch, at most 9 refills), token-level loss averaging, no KL term, and the clipped
# surrogate with epsilon low 0.2 / high 0.28 (one policy update per batch, as in Step 6a, so the ratio is 1 and the
# clip never binds: kept for form, stated in the amendment). Seed 0, fresh LoRA.
# Then Step 15's pools on questions 3000-4999 (must reproduce Step 15's queries), read shown at t = 1 and t = 3.
# Analysis: research/mapslab/stage0.py (section S0C). Questions 3000-4999 are reused: exploratory.
#
# Kaggle: GPU T4 x2 (one used) | Internet ON. Also runs on Colab (GPU runtime): outputs go to the current folder.
# Smoke: SMOKE = True (3 steps, 12 questions) -> checks PASS -> full (about 5-7 h).
# Output: step20_dapo_{eval,traj}.csv, _train_log.csv, _summary.json, step20_dapo_seed0_adapter/.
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

SMOKE = os.environ.get("STEP20_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
METHOD = "grpo"
HIDE_TRAIN = False
EPS_LOW, EPS_HIGH = 0.2, 0.28                        # DAPO clip-higher
MAX_REFILLS = 9                                      # dynamic sampling: up to 80 prompts per step
RUN_TAG = "step20_dapo"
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
SEEDS = tuple(int(x) for x in os.environ.get("STEP20_SEEDS", "0").split(","))  # seed 0 first; 2027-01-02 amendment: seeds 1, 2 as separate runs
LR = {"sft": 1e-4, "grpo": 3e-5}[METHOD]
SEED0_E1 = {"sft": 71.53, "grpo": 67.93}[METHOD]
G = 4
KL_BETA = 0.02
TEMPERATURE = 1.0
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")

# evaluation: Step 15's pools on questions 3000-4999
ADAPTERS = {"seed0": "adapters/step11_sft", "query": "adapters/step6b/query"}
SRC = "pools_grpo"
VIEW = "shown"
READ_TS = (1, 3)
BLOCK_SIZE = 1000
BLOCKS = [3000] if SMOKE else [3000, 4000]
N_EVAL = 12 if SMOKE else BLOCK_SIZE
TOP_K, SEARCH_DEPTH, MAX_ROUNDS = 3, 20, 3
DUP_QUERY_SIM = 0.92
GEN_BATCH = 16
MAX_PASSAGE_WORDS = 250
MAX_NEW_TOKENS = 24
READ_BATCH = 8
PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
           "distractor/validation/0000.parquet")
REPO = "KumarPriyam123/marl-maps"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
RUN_TAG += "" if SEEDS == (0,) else "_s" + "".join(map(str, SEEDS))
TAG = f"{RUN_TAG}{'_smoke' if SMOKE else ''}"
random.seed(SEED); np.random.seed(SEED)
print("SMOKE =", SMOKE, "| METHOD =", METHOD, "| lr:", LR, "| seeds:", SEEDS, "| steps:", N_STEPS)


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

embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
def embed(texts):
    return embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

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
TRAJDF = None                                         # not needed here
print("adapters fetched:", ADAPTERS)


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
model = PeftModel.from_pretrained(base, f"{OUT}/adapters/seed0", adapter_name="seed0")
torch.manual_seed(SEED)
model.add_adapter("tuned", LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                    task_type="CAUSAL_LM"))
model.set_adapter("tuned")
for n, p in model.named_parameters():               # only the new LoRA trains; fp32 for stable Adam
    p.requires_grad = ".tuned." in n
    if p.requires_grad:
        p.data = p.data.float()
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable LoRA parameters:", n_train)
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
def generate(prompts, adapter, max_new=MAX_NEW_TOKENS):
    """Greedy batch generation with one adapter active (None = untrained base)."""
    model.eval()
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx, torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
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

def eval_e1(adapter, hide=HIDE_TRAIN):
    preds = []
    for b in range(0, len(e1_items), READ_BATCH):
        chunk = list(range(b, min(b + READ_BATCH, len(e1_items))))
        texts, *_ = generate([prompt_text(e1_items[i]["question"], E1_POOLS[i], hide) for i in chunk], adapter)
        preds += [first_line(t) for t in texts]
    golds = [it["answer"] for it in e1_items]
    return {"F1": round(100 * float(np.mean([f1(p, g) for p, g in zip(preds, golds)])), 2),
            "EM": round(100 * float(np.mean([em(p, g) for p, g in zip(preds, golds)])), 2),
            "words": round(float(np.mean([len(normalize(p).split()) for p in preds])), 2)}


# %% CELL 7 — GRPO at each new learning rate (same batches, same init); pick on E1
def train_grpo(lr, seed):
    """Step 6a's GRPO loop with DAPO: dynamic sampling, token-level loss, no KL, clip-higher surrogate."""
    model.set_adapter("tuned")
    for n, p in model.named_parameters():
        p.requires_grad = ".tuned." in n
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    torch.manual_seed(seed)
    log, t_run, start = [], time.time(), 0
    CK = f"{OUT}/{TAG}_seed{seed}_ckpt.pt"                # mid-training checkpoint (Colab sessions can drop)
    if os.path.exists(CK):
        ck = torch.load(CK, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, ck["lora"], adapter_name="tuned")
        for n, p in model.named_parameters():
            if ".tuned." in n:
                p.data = p.data.float()
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        log, start = ck["log"], ck["step"]
        torch.set_rng_state(ck["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"  resuming seed {seed} from step {start}")
    for step in range(start, N_STEPS):
        t0 = time.time()
        rng = random.Random(seed * 100003 + step)        # first draw = Step 6a's batch and pools
        keep_seq, keep_att, keep_cm, keep_adv, keep_R = [], [], [], [], []
        n_drawn, n_inf, refills, R_first = 0, 0, 0, None
        while n_inf < PROMPTS_PER_STEP and refills <= MAX_REFILLS:
            batch = rng.sample(train_items, PROMPTS_PER_STEP)
            prompts = [prompt_text(it["question"], train_pool(it, rng)) for it in batch]
            plen, seqs, pmask = sample(prompts, G)
            comp = seqs[:, plen:]
            cmask = completion_mask(comp)
            attn = torch.cat([pmask.repeat_interleave(G, 0), cmask], dim=1)
            texts = tok.batch_decode(comp, skip_special_tokens=True)
            R = torch.tensor([reward(tx, batch[i // G]["answer"]) for i, tx in enumerate(texts)])
            if R_first is None:
                R_first = R
            Rg = R.view(PROMPTS_PER_STEP, G)
            adv = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4))
            n_drawn += PROMPTS_PER_STEP
            for gi in range(PROMPTS_PER_STEP):
                if float(Rg[gi].std()) > 1e-6 and n_inf < PROMPTS_PER_STEP:
                    rows = list(range(gi * G, gi * G + G))
                    keep_seq += [seqs[r] for r in rows]; keep_att += [attn[r] for r in rows]
                    keep_cm += [cmask[r] for r in rows]; keep_adv += adv[gi].tolist(); keep_R += Rg[gi].tolist()
                    n_inf += 1
            refills += 1
        model.train(); opt.zero_grad(set_to_none=True)
        n_rows = len(keep_seq)
        tot_tok = float(sum(int(m.sum()) for m in keep_cm)) or 1.0
        clip_frac, n_mb = 0.0, 0
        for b in range(0, n_rows, MICRO_BATCH):
            mb = list(range(b, min(b + MICRO_BATCH, n_rows)))
            comp_len = max(int(keep_cm[i].shape[0]) for i in mb)
            L = max(int(keep_seq[i].shape[0]) for i in mb)
            seq = torch.full((len(mb), L), tok.pad_token_id, device=DEVICE)
            att = torch.zeros((len(mb), L), dtype=torch.long, device=DEVICE)
            cm = torch.zeros((len(mb), comp_len), device=DEVICE)
            for j, i in enumerate(mb):                   # left pad the prompt, completion at the end
                cl = int(keep_cm[i].shape[0])
                seq[j, L - keep_seq[i].shape[0]:] = keep_seq[i]
                att[j, L - keep_att[i].shape[0]:] = keep_att[i]
                cm[j, comp_len - cl:] = keep_cm[i].float()
            lp = token_logprobs(seq, att, comp_len)
            ratio = torch.exp(lp - lp.detach())          # one update per batch: old policy = current
            A = torch.tensor([keep_adv[i] for i in mb], device=DEVICE).unsqueeze(1)
            surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - EPS_LOW, 1 + EPS_HIGH) * A)
            loss = -(surr * cm).sum() / tot_tok           # token-level averaging over the whole batch
            scaler.scale(loss).backward()
            clip_frac += float(((ratio - 1).abs() > 1e-6).float().mean()); n_mb += 1
        if n_rows:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
        log.append({"seed": seed, "step": step, "reward_mean": float(R_first.mean()),
                    "reward_kept_mean": float(np.mean(keep_R)) if keep_R else float("nan"),
                    "informative_groups": n_inf, "prompts_drawn": n_drawn, "refills": refills - 1,
                    "first_draw_informative": int(sum(float(R_first.view(PROMPTS_PER_STEP, G)[g].std()) > 1e-6
                                                      for g in range(PROMPTS_PER_STEP))),
                    "loss": float("nan"), "clip_frac": clip_frac / max(n_mb, 1), "sec": round(time.time() - t0, 1)})
        if (step + 1) % 25 == 0 and step + 1 < N_STEPS:
            torch.save({"lora": get_peft_model_state_dict(model, adapter_name="tuned"), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "log": log, "step": step + 1, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, CK)
        if step % 25 == 0 or step + 1 == N_STEPS:
            L_ = log[-25:]
            print(f"  seed {seed} step {step + 1}/{N_STEPS} | reward(last25)={np.mean([x['reward_mean'] for x in L_]):.3f}"
                  f" | informative {log[-1]['informative_groups']}/8 from {log[-1]['prompts_drawn']} prompts"
                  f" | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
    return log

def sft_batch(batch, rng):
    """Prompt + gold answer + end of turn; loss only on the answer tokens."""
    seqs, labs = [], []
    for it in batch:
        p_ids = tok(prompt_text(it["question"], train_pool(it, rng), HIDE_TRAIN), add_special_tokens=False)["input_ids"]
        a_ids = tok(it["answer"] + END, add_special_tokens=False)["input_ids"]
        seqs.append(p_ids + a_ids); labs.append([-100] * len(p_ids) + a_ids)
    return seqs, labs

def pad(seqs, labs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id); lab = torch.full((len(seqs), L), -100)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):        # left pad, as in generation
        ids[i, L - len(s):] = torch.tensor(s); lab[i, L - len(s):] = torch.tensor(l); att[i, L - len(s):] = 1
    return ids.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)

def train_sft(lr, seed):
    """Step 11's SFT loop, unchanged except the seed."""
    model.set_adapter("tuned")
    torch.manual_seed(seed)
    for n, p in model.named_parameters():
        p.requires_grad = ".tuned." in n
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    log, t_run = [], time.time()
    for step in range(N_STEPS):
        t0 = time.time()
        rng = random.Random(seed * 100003 + step)        # seed 0 = Step 6a's batches and pools
        batch = rng.sample(train_items, PROMPTS_PER_STEP)
        seqs, labs = sft_batch(batch, rng)
        n_tok = sum(sum(1 for x in l if x != -100) for l in labs)
        model.train(); opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for b in range(0, len(seqs), MICRO_BATCH):
            ids, lab, att = pad(seqs[b:b + MICRO_BATCH], labs[b:b + MICRO_BATCH])
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            A = int((lab != -100).sum(1).max())          # answers sit at the end (left padding)
            kw = {KEEP_ARG: A + 1} if KEEP_ARG else {}   # logits only where they are needed
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos, **kw).logits
            lp = torch.log_softmax(logits[:, -(A + 1):-1].float(), -1)
            tgt = lab[:, -A:]
            m = tgt != -100
            nll = -lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)[m].sum()
            scaler.scale(nll / n_tok).backward()        # token mean over the whole step
            loss_sum += float(nll)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        log.append({"seed": seed, "step": step, "loss": loss_sum / n_tok, "answer_tokens": n_tok,
                    "sec": round(time.time() - t0, 2)})
        if step % 25 == 0 or step + 1 == N_STEPS:
            L = log[-25:]
            print(f"  seed {seed} step {step + 1}/{N_STEPS} | loss(last25)={np.mean([x['loss'] for x in L]):.4f}"
                  f" | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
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

from peft.tuners.lora import LoraLayer

def reinit(seed):
    """Fresh LoRA initialisation for this seed (A random, B zero, as peft's default)."""
    torch.manual_seed(seed)
    for mod in model.modules():
        if isinstance(mod, LoraLayer) and "tuned" in mod.lora_A:
            mod.reset_lora_parameters("tuned", True)
    for n, p in model.named_parameters():
        if ".tuned." in n:
            p.data = p.data.float()

DONE_FILE = f"{OUT}/{TAG}_done.pkl"
done = pd.read_pickle(DONE_FILE) if os.path.exists(DONE_FILE) else {}
E1_SHOWN_SFT0 = eval_e1("seed0", hide=False)            # Step 11 reader, its own prompt: must give 71.53
TRAIN_LOG = []
for seed in SEEDS:
    adir = f"{OUT}/{TAG}_seed{seed}_adapter"
    if seed in done and os.path.isdir(adir):
        print("already trained:", seed, done[seed]["E1"]); TRAIN_LOG += done[seed]["log"]; continue
    reinit(seed)                                        # same fresh-LoRA init path for every seed
    lg = train_grpo(LR, seed)
    res = eval_e1("tuned")
    save_adapter(adir)
    done[seed] = {"E1": res, "log": lg}; TRAIN_LOG += lg
    pd.to_pickle(done, DONE_FILE)
    print(f"seed {seed}: E1 {res}")
E1_UNTRAINED = eval_e1(None)
CHECKS_RELOAD = {}
for seed in SEEDS:                                      # load each saved adapter for reading; must reproduce its E1
    model.load_adapter(f"{OUT}/{TAG}_seed{seed}_adapter", adapter_name=f"dapo_s{seed}")
    CHECKS_RELOAD[seed] = eval_e1(f"dapo_s{seed}")["F1"]
print("reloaded E1:", CHECKS_RELOAD)


# %% CELL 8 — Step 15's pools on questions 3000-4999, read by the DAPO reader ==============
model.eval()
base.config.use_cache = True
model.load_adapter(f"{OUT}/adapters/query", adapter_name="query")   # original query agent (Step 6b)
QUERY_SYS = ("You are a retrieval query generation agent.\n"
    "Generate exactly one NEW QUERY that helps answer the QUESTION or fills gaps "
    "not covered by EXISTING QUERIES and RETRIEVED DOCUMENTS, and differs from all "
    "existing queries.\nOutput rules: keywords only; no stopwords or connectors; "
    "max 8 keywords separated by single spaces. Output only the query text.")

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

def build_val_block(start):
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

READERS = {f"1.5B_dapo_s{k}": f"dapo_s{k}" for k in SEEDS}

def read_all(items, qmap, block):
    rows = []
    order = sorted(range(len(items)), key=lambda i: items[i]["n_passages"])
    for reader, adapter in READERS.items():
        t0 = time.time()
        for b in range(0, len(order), READ_BATCH):
            idx = order[b:b + READ_BATCH]
            texts, n_in, n_out, lat = generate([prompt_text(qmap[items[i]["id"]]["question"], items[i]["pool"], VIEW == "hidden")
                                                for i in idx], adapter)
            for i, tx, ni, no in zip(idx, texts, n_in, n_out):
                it, q = items[i], qmap[items[i]["id"]]
                p = first_line(tx)
                rows.append({"block": block, "set": SRC, "view": VIEW, "id": it["id"], "qtype": q["qtype"],
                             "t": it["t"], "reader": reader, "gold": q["answer"], "pred": p,
                             "pred_words": len(normalize(p).split()), "em": em(p, q["answer"]),
                             "f1": round(f1(p, q["answer"]), 4), "gold_covered": it["gold_covered"],
                             "n_passages": it["n_passages"], "prompt_tokens": ni, "completion_tokens": no,
                             "latency_s": round(lat, 4)})
            if (b // READ_BATCH) % 100 == 0:
                print(f"  block {block} {reader}: {b + len(idx)}/{len(order)} | {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)

EVAL, TRAJS = [], []
t_run = time.time()
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_block{block}.pkl"
    if os.path.exists(ck):
        ev, tr = pd.read_pickle(ck); EVAL.append(ev); TRAJS.append(tr); print("loaded", ck); continue
    passages, qrows = build_val_block(block)
    E = embed([f"{p['title']}: {p['text']}" for p in passages])
    index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
    print(f"block {block}: {len(passages)} passages | {len(qrows)} questions")
    tr, pools = collect(qrows, passages, index, "query", SRC)
    tr["block"] = block
    items = [{"set": SRC, "view": VIEW, "id": qid, "t": t, "pool": pool, "gold_covered": cov, "n_passages": npas}
             for (qid, t), (pool, cov, npas) in pools.items() if t in READ_TS]
    ev = read_all(items, {q["id"]: q for q in qrows}, block)
    pd.to_pickle((ev, tr), ck)
    EVAL.append(ev); TRAJS.append(tr)
    print(f"block {block} done | {time.time() - t_run:.0f}s")


# %% CELL 9 — checks, save =====================================================
allr = pd.concat(EVAL, ignore_index=True)
traj = pd.concat(TRAJS, ignore_index=True)
TL = pd.DataFrame(TRAIN_LOG)
r15 = pd.read_csv(io.BytesIO(fetch("results/step15_confirm_traj.csv")), dtype={"id": str}, keep_default_na=False, na_values=[""])
j = traj.merge(r15[["block", "id", "t", "query"]].rename(columns={"query": "q15"}), on=["block", "id", "t"])
q_ident = float((j["query"] == j.q15).mean())
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "hide_train": HIDE_TRAIN, "lr": LR, "seeds": list(SEEDS),
                    "n_steps": N_STEPS, "blocks": BLOCKS, "n_eval_per_block": N_EVAL, "view": VIEW,
                    "prereg": "research/PREREG_stage0.md"},
           "E1": {"untrained": E1_UNTRAINED, **{f"seed{s}": done[s]["E1"] for s in SEEDS}},
           "E1_step11_sft_shown_check": E1_SHOWN_SFT0,
           "F1_by_t": {r: {int(t): round(100 * g.f1.mean(), 2) for t, g in d.groupby("t")} for r, d in allr.groupby("reader")},
           "coverage_by_t": {int(t): round(100 * g.gold_covered.mean(), 2) for t, g in traj.groupby("t")},
           "step15_query_identical_pct": round(100 * q_ident, 2),
           "dynamic_sampling": {"first_draw_informative_pct": round(100 * float(TL.first_draw_informative.mean()) / PROMPTS_PER_STEP, 2),
                                "mean_prompts_drawn": round(float(TL.prompts_drawn.mean()), 2),
                                "steps_full_8": round(100 * float((TL.informative_groups == PROMPTS_PER_STEP).mean()), 2)}}
k = max(1, min(25, N_STEPS // 2))
n_items = len(READ_TS) * N_EVAL * len(BLOCKS)
checks = {
    "every seed trained every step": all(int((TL.seed == s).sum()) == N_STEPS for s in SEEDS),
    "no NaN rewards in training log": bool(np.isfinite(TL.reward_mean.values).all()),
    "reward rises (full run only)": SMOKE or all(TL[TL.seed == s].reward_mean.tail(k).mean() > TL[TL.seed == s].reward_mean.head(k).mean() for s in SEEDS),
    "every step has 8 informative groups (>=95% of steps)": float((TL.informative_groups == PROMPTS_PER_STEP).mean()) >= 0.95,
    "Step 11 SFT reader reproduces its E1 71.53 (±0.5)": SMOKE or abs(E1_SHOWN_SFT0["F1"] - 71.53) <= 0.5,
    "reloaded adapters reproduce their E1 (±0.5)": all(abs(CHECKS_RELOAD[s] - done[s]["E1"]["F1"]) <= 0.5 for s in SEEDS),
    "seeds differ from each other": SMOKE or len({json.dumps(done[s]["E1"]) for s in SEEDS}) == len(SEEDS),
    "every question has 4 steps": bool((traj.groupby(["block", "id"]).t.count() == MAX_ROUNDS + 1).all())
                                  and traj.groupby(["block", "id"]).ngroups == N_EVAL * len(BLOCKS),
    "every reader read every item": all(len(d) == n_items for _, d in allr.groupby("reader")),
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
    "Step 15 queries reproduced (>=98%)": len(j) == len(traj) and q_ident >= 0.98,
    "questions 3000-4999 only": min(BLOCKS) >= 3000,
}
checks = {a: bool(b) for a, b in checks.items()}
summary["meta"]["checks"] = checks
for a, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {a}")
TL.to_csv(f"{OUT}/{TAG}_train_log.csv", index=False)
allr.to_csv(f"{OUT}/{TAG}_eval.csv", index=False)
traj.to_csv(f"{OUT}/{TAG}_traj.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n----- PASTE THIS BACK -----")
print(json.dumps({k: v for k, v in summary.items() if k != "meta"} | {"checks": checks}))
print("---------------------------")
print("download with `kaggle kernels output`, then commit results/ and adapters/step20_dapo_seed0/")
