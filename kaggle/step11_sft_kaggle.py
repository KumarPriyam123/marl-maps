# =============================================================================
# MARL-MAPS · STEP 11 — SFT READER BASELINE (workshop plan step 4)
#
# Does the answer agent need GRPO, or does plain supervised fine-tuning on the same data do as well?
# A LoRA-SFT reader is trained on exactly what the Step 6a GRPO reader saw: the same HotpotQA TRAIN
# questions, the same 250 steps x 8 prompts drawn by the same per-step seeds, the same pipeline-shaped
# evidence pools (train_pool), the same prompt, the same LoRA (r 16, alpha 32, attention projections).
# Only the loss differs: cross-entropy on the gold answer (+ end of turn) instead of GRPO on F1 + 0.5 EM.
#
# Learning rate (frozen rule): train at 3e-5 (GRPO's own), 1e-4 and 3e-4 from the same LoRA initialisation;
# keep the one with the highest greedy F1 on E1 = the 300 held-out TRAIN questions (never on validation).
# The chosen SFT reader then re-reads exactly the Step 8 fresh-question pools (questions 1000-2999, logged
# queries replayed on each block's own corpus), both query agents, queries shown and hidden, t = 1 and 3.
# A validation subset re-reads the untrained and GRPO readers to confirm the replay reproduces Step 8.
# Decoding matched to Step 8: greedy, max 24 new tokens, repetition_penalty 1.0.
# Analysis: research/mapslab/sft.py (section A4), decision rules from the 2026-12-21 panel.
#
# Kaggle: GPU T4 x2 (one used) | Internet ON | secret GITHUB_TOKEN optional (only to push results).
# Run from the CLI: research/kaggle_run.md. Smoke: SMOKE = True (5 steps, 12 questions) -> checks PASS -> full.
# Output: step11_sft_eval.csv, step11_sft_train_log.csv, step11_sft_summary.json, step11_sft_adapter/.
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

SMOKE = os.environ.get("STEP11_SMOKE", "1") == "1"  # the CLI runner rewrites this line for the full run
RUN_TAG = "step11_sft"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
SEED = 0

# training: matched to Step 6a (kaggle/step6a_kaggle.py)
N_STEPS = 5 if SMOKE else 250
PROMPTS_PER_STEP = 8
MICRO_BATCH = 4
LORA_R, LORA_ALPHA = 16, 32
N_TRAIN_Q = 4000
N_E1 = 300                                   # same held-out TRAIN questions as Step 6a
N_E1_EVAL = 24 if SMOKE else N_E1
LRS = (3e-5, 1e-4, 3e-4)
TRAIN_PARQUET = ("hf://datasets/hotpotqa/hotpot_qa@refs/convert/parquet/"
                 "distractor/train/0000.parquet")

# evaluation: matched to Step 8 / Step 10
ADAPTERS = {"answer": "adapters/step6a"}     # the GRPO reader, for the validation re-read only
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


# %% CELL 5 — model: GRPO adapter (frozen) + a fresh SFT LoRA ==================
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
model.add_adapter("sft", LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                    task_type="CAUSAL_LM"))
model.set_adapter("sft")
for n, p in model.named_parameters():               # only the SFT LoRA trains; fp32 for stable Adam
    p.requires_grad = ".sft." in n
    if p.requires_grad:
        p.data = p.data.float()
INIT = {k: v.detach().clone() for k, v in get_peft_model_state_dict(model, adapter_name="sft").items()}
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable SFT parameters:", n_train)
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


# %% CELL 7 — SFT at each learning rate (same batches, same init); pick on E1 ===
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

def train_sft(lr):
    set_peft_model_state_dict(model, INIT, adapter_name="sft")
    model.set_adapter("sft")
    for n, p in model.named_parameters():
        p.requires_grad = ".sft." in n
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    log, t_run = [], time.time()
    for step in range(N_STEPS):
        t0 = time.time()
        rng = random.Random(SEED * 100003 + step)        # the same batch and pools as Step 6a's step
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
        log.append({"lr": lr, "step": step, "loss": loss_sum / n_tok, "answer_tokens": n_tok,
                    "sec": round(time.time() - t0, 2)})
        if step % 25 == 0 or step + 1 == N_STEPS:
            L = log[-25:]
            print(f"  lr {lr:g} step {step + 1}/{N_STEPS} | loss(last25)={np.mean([x['loss'] for x in L]):.4f}"
                  f" | {log[-1]['sec']}s/step | {time.time() - t_run:.0f}s")
    return log

from safetensors.torch import save_file, load_file

def save_adapter(adir):
    """Standalone LoRA (loads with PeftModel.from_pretrained on the base model)."""
    os.makedirs(adir, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.float16).contiguous()
          for k, v in get_peft_model_state_dict(model, adapter_name="sft").items()}
    save_file(sd, f"{adir}/adapter_model.safetensors")
    cfg = model.peft_config["sft"]
    cfg.base_model_name_or_path = MODEL
    cfg.save_pretrained(adir)

SWEEP_FILE = f"{OUT}/{TAG}_sweep.pkl"
sweep = pd.read_pickle(SWEEP_FILE) if os.path.exists(SWEEP_FILE) else {}
TRAIN_LOG = []
for lr in LRS:
    adir = f"{OUT}/{TAG}_adapter_lr{lr:g}"
    if lr in sweep and os.path.isdir(adir):
        print("already trained:", lr, sweep[lr]["E1"]); TRAIN_LOG += sweep[lr]["log"]; continue
    lg = train_sft(lr)
    res = eval_e1("sft")
    save_adapter(adir)
    sweep[lr] = {"E1": res, "log": lg}; TRAIN_LOG += lg
    pd.to_pickle(sweep, SWEEP_FILE)
    print(f"lr {lr:g}: E1 {res}")
E1_UNTRAINED, E1_GRPO = eval_e1(None), eval_e1("answer")
BEST_LR = max(LRS, key=lambda lr: (sweep[lr]["E1"]["F1"], -lr))  # ties -> the smaller step size
print("E1 untrained:", E1_UNTRAINED, "| E1 GRPO:", E1_GRPO, "| chosen SFT lr:", BEST_LR)
set_peft_model_state_dict(model, load_file(f"{OUT}/{TAG}_adapter_lr{BEST_LR:g}/adapter_model.safetensors"),
                          adapter_name="sft")
E1_CHECK = eval_e1("sft")                               # the reloaded adapter must reproduce its E1
print("reloaded chosen adapter, E1:", E1_CHECK)
shutil.copytree(f"{OUT}/{TAG}_adapter_lr{BEST_LR:g}", f"{OUT}/{TAG}_adapter", dirs_exist_ok=True)


# %% CELL 8 — replay Step 8 pools and read them (checkpointed per block) =======
READERS = {"1.5B_sft": "sft", "1.5B_untrained": None, "1.5B_grpo": "answer"}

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
for block in BLOCKS:
    ck = f"{OUT}/{TAG}_lr{BEST_LR:g}_block{block}.pkl"
    if os.path.exists(ck):
        ev, m = pd.read_pickle(ck); EVAL.append(ev); MATCH += m; print("loaded", ck); continue
    passages, val = build_block(block)
    items, m = replay_block(block, passages, val)
    print(f"block {block}: {len(items)} items | coverage matches Step 8 log {100 * np.mean(m):.1f}%")
    rows = read(items, val, block, "1.5B_sft")
    vitems = [it for it in items if it["valid"] and it["t"] == 1]
    rows += read(vitems, val, block, "1.5B_untrained") + read(vitems, val, block, "1.5B_grpo")
    ev = pd.DataFrame(rows)
    pd.to_pickle((ev, m), ck)
    EVAL.append(ev); MATCH += m
    print(f"block {block} done | {time.time() - t_run:.0f}s so far")
REBUILD_MATCH = float(np.mean(MATCH))


# %% CELL 9 — quick view, checks, save =========================================
allr = pd.concat(EVAL, ignore_index=True)
TL = pd.DataFrame(TRAIN_LOG)
summary = {"meta": {"run_tag": RUN_TAG, "smoke": SMOKE, "model": MODEL, "n_steps": N_STEPS,
                    "prompts_per_step": PROMPTS_PER_STEP, "lora": [LORA_R, LORA_ALPHA], "lrs": list(LRS),
                    "chosen_lr": BEST_LR, "trainable_params": int(n_train), "n_train_q": len(train_items),
                    "n_e1": len(e1_items), "blocks": BLOCKS, "n_eval_per_block": N_EVAL,
                    "n_valid_per_block": N_VALID, "read_ts": READ_TS, "rebuild_match": round(REBUILD_MATCH, 4)},
           "E1": {"untrained": E1_UNTRAINED, "grpo": E1_GRPO,
                  "sft": {f"{lr:g}": sweep[lr]["E1"] for lr in LRS}, "sft_chosen_reloaded": E1_CHECK},
           "train": {f"{lr:g}": {"loss_first25": round(float(TL[TL.lr == lr].loss.head(25).mean()), 4),
                                 "loss_last25": round(float(TL[TL.lr == lr].loss.tail(25).mean()), 4),
                                 "sec_per_step": round(float(TL[TL.lr == lr].sec.mean()), 2)} for lr in LRS},
           "results": {}}
for (reader, src, view, t), d in allr.groupby(["reader", "set", "view", "t"]):
    summary["results"][f"{reader}/{src}/{view}/t{t}"] = {"F1": round(100 * d.f1.mean(), 2),
                                                         "EM": round(100 * d.em.mean(), 2),
                                                         "words": round(float(d.pred_words.mean()), 2), "n": int(len(d))}
K_LOSS = max(1, min(25, N_STEPS // 2))                  # first vs last steps, never overlapping
n_sft = len(SOURCES) * len(VIEWS) * len(READ_TS) * N_EVAL * len(BLOCKS)
checks = {
    "SFT trained every step at every LR": all(int((TL.lr == lr).sum()) == N_STEPS for lr in LRS),
    "no NaN in training loss": bool(np.isfinite(TL.loss.values).all()),
    "loss falls at the chosen LR": bool(TL[TL.lr == BEST_LR].loss.tail(K_LOSS).mean() < TL[TL.lr == BEST_LR].loss.head(K_LOSS).mean()),
    "reloaded adapter reproduces its E1 (±0.5)": abs(E1_CHECK["F1"] - sweep[BEST_LR]["E1"]["F1"]) <= 0.5,
    "pools rebuilt faithfully (>=95%)": REBUILD_MATCH >= 0.95,
    "SFT reader read every item": int((allr.reader == "1.5B_sft").sum()) == n_sft,
    "validation readers read the subset": int((allr.reader == "1.5B_grpo").sum()) == int((allr.reader == "1.5B_untrained").sum()) > 0,
    "no empty answers (<5%)": (allr.pred.str.strip() == "").mean() < 0.05,
    "no prompt truncated (<32k tokens)": bool(allr.prompt_tokens.max() < 32000),
}
checks = {k: bool(v) for k, v in checks.items()}
summary["meta"]["checks"] = checks
for k, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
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
        push(f"{OUT}/{fn}", f"results/{fn}")
    for fn in os.listdir(f"{OUT}/{TAG}_adapter"):
        push(f"{OUT}/{TAG}_adapter/{fn}", f"adapters/{TAG}/{fn}")
    print(f"pushed to github.com/{REPO}")
else:
    print("no GITHUB_TOKEN secret: results stay in the notebook Output "
          f"({TAG}_eval.csv, {TAG}_train_log.csv, {TAG}_summary.json, {TAG}_adapter/); "
          "download them with `kaggle kernels output`")
