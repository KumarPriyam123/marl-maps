# =============================================================================
# MARL-MAPS · STEP 14 — READER TRAINING SEEDS (closeout plan step 3a; research/PREREG_closeout.md)
#
# Trains two more seeds (1, 2) of one reader recipe, chosen by METHOD:
#   sft  : Step 11 recipe (lr 1e-4, cross-entropy on the gold answer)      seed 0 = adapters/step11_sft
#   grpo : Step 6a recipe (lr 3e-5 confirmed by Step 13, G 4, KL 0.02)       seed 0 = adapters/step6a
# Frozen: TRAIN questions, E1 questions, evidence-pool construction, LoRA size, steps, hyper-parameters.
# The seed changes only batch order (random.Random(seed * 100003 + step)), LoRA initialisation, dropout and
# (GRPO) rollout sampling. Every seed's E1 (300 held-out TRAIN questions) is reported; the seed-0 adapter is
# re-scored on E1 as a check (SFT 71.53, GRPO 67.93).
# The new adapters are then read on the untouched questions 3000-4999 by Step 15 (kaggle/step15_confirm_kaggle.py).
#
# Kaggle: GPU T4 x2 (one used) | Internet ON. One kernel per METHOD (they can run side by side).
# Smoke: SMOKE = True (3 steps per seed) -> checks PASS -> full (SFT ~1.5 h, GRPO ~3.5-4 h).
# Output: step14_{method}_summary.json, step14_{method}_train_log.csv, step14_{method}_seed{1,2}_adapter/.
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

SMOKE = os.environ.get("STEP14_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
METHOD = os.environ.get("STEP14_METHOD", "sft")       # the CLI runner rewrites this line: sft or grpo
assert METHOD in ("sft", "grpo")
RUN_TAG = f"step14_{METHOD}"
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
SEEDS = (1, 2)
LR = {"sft": 1e-4, "grpo": 3e-5}[METHOD]
SEED0_E1 = {"sft": 71.53, "grpo": 67.93}[METHOD]
G = 4
KL_BETA = 0.02
TEMPERATURE = 1.0
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")

# evaluation: matched to Step 8 / Step 10
ADAPTERS = {"seed0": {"sft": "adapters/step11_sft", "grpo": "adapters/step6a"}[METHOD]}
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
def train_grpo(lr, seed):
    """Step 6a's GRPO loop, unchanged except the seed."""
    model.set_adapter("tuned")
    for n, p in model.named_parameters():
        p.requires_grad = ".tuned." in n
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    torch.manual_seed(seed)
    log, t_run = [], time.time()
    for step in range(N_STEPS):
        t0 = time.time()
        rng = random.Random(seed * 100003 + step)        # seed 0 = Step 6a's batches and pools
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
        log.append({"seed": seed, "step": step, "reward_mean": float(R.mean()),
                    "f1_mean": float(np.mean([f1(first_line(tx), batch[i // G]["answer"]) for i, tx in enumerate(texts)])),
                    "live_groups": int(live.sum()) // G, "kl": kl_sum / n_seq, "sec": round(time.time() - t0, 1)})
        if step % 25 == 0 or step + 1 == N_STEPS:
            L = log[-25:]
            print(f"  seed {seed} step {step + 1}/{N_STEPS} | reward(last25)={np.mean([x['reward_mean'] for x in L]):.3f}"
                  f" | kl={log[-1]['kl']:.4f} | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
    return log

def sft_batch(batch, rng):
    """Prompt + gold answer + end of turn; loss only on the answer tokens."""
    seqs, labs = [], []
    for it in batch:
        p_ids = tok(prompt_text(it["question"], train_pool(it, rng)), add_special_tokens=False)["input_ids"]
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
E1_SEED0 = eval_e1("seed0")
print("seed 0 E1:", E1_SEED0)
TRAIN_LOG = []
for seed in SEEDS:
    adir = f"{OUT}/{TAG}_seed{seed}_adapter"
    if seed in done and os.path.isdir(adir):
        print("already trained:", seed, done[seed]["E1"]); TRAIN_LOG += done[seed]["log"]; continue
    reinit(seed)
    lg = (train_sft if METHOD == "sft" else train_grpo)(LR, seed)
    res = eval_e1("tuned")
    save_adapter(adir)
    done[seed] = {"E1": res, "log": lg}; TRAIN_LOG += lg
    pd.to_pickle(done, DONE_FILE)
    print(f"seed {seed}: E1 {res}")
E1_UNTRAINED = eval_e1(None)
CHECKS_RELOAD = {}
for seed in SEEDS:                                      # each saved adapter must reproduce its E1
    set_peft_model_state_dict(model, load_file(f"{OUT}/{TAG}_seed{seed}_adapter/adapter_model.safetensors"),
                              adapter_name="tuned")
    CHECKS_RELOAD[seed] = eval_e1("tuned")["F1"]


# %% CELL 8 — checks, save =====================================================
TL = pd.DataFrame(TRAIN_LOG)
lossc = "loss" if METHOD == "sft" else "reward_mean"
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "method": METHOD, "lr": LR, "seeds": list(SEEDS),
                    "n_steps": N_STEPS, "prompts_per_step": PROMPTS_PER_STEP, "lora": [LORA_R, LORA_ALPHA],
                    "n_train_q": len(train_items), "n_e1": len(e1_items), "seed0_adapter": ADAPTERS["seed0"]},
           "E1": {"untrained": E1_UNTRAINED, "seed0": E1_SEED0, **{f"seed{s}": done[s]["E1"] for s in SEEDS}},
           "train": {f"seed{s}": {f"{lossc}_first25": round(float(TL[TL.seed == s][lossc].head(25).mean()), 4),
                                  f"{lossc}_last25": round(float(TL[TL.seed == s][lossc].tail(25).mean()), 4),
                                  "sec_per_step": round(float(TL[TL.seed == s].sec.mean()), 2),
                                  **({"live_group_rate": round(float(TL[TL.seed == s].live_groups.mean() / PROMPTS_PER_STEP), 4),
                                      "kl_last25": round(float(TL[TL.seed == s].kl.tail(25).mean()), 5)} if METHOD == "grpo" else {})}
                     for s in SEEDS}}
k = max(1, min(25, N_STEPS // 2))
checks = {
    "every seed trained every step": all(int((TL.seed == s).sum()) == N_STEPS for s in SEEDS),
    "no NaN in training log": bool(np.isfinite(TL[lossc].values).all()),
    "seed-0 adapter reproduces its E1 (±0.5)": SMOKE or abs(E1_SEED0["F1"] - SEED0_E1) <= 0.5,
    "reloaded adapters reproduce their E1 (±0.5)": all(abs(CHECKS_RELOAD[s] - done[s]["E1"]["F1"]) <= 0.5 for s in SEEDS),
    "seeds differ from each other": done[SEEDS[0]]["E1"] != done[SEEDS[1]]["E1"] or SMOKE,
}
if METHOD == "sft":
    checks["loss falls (full run only)"] = SMOKE or all(TL[TL.seed == s].loss.tail(k).mean() < TL[TL.seed == s].loss.head(k).mean() for s in SEEDS)
checks = {a: bool(b) for a, b in checks.items()}
summary["meta"]["checks"] = checks
for a, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {a}")
TL.to_csv(f"{OUT}/{TAG}_train_log.csv", index=False)
with open(f"{OUT}/{TAG}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n----- PASTE THIS BACK -----")
print(json.dumps(summary))
print("---------------------------")
print("no push from here: download with `kaggle kernels output`, then commit results/ and adapters/step14_{method}_seed{1,2}/")
