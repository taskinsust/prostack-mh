"""CP-06 GPU runner: remaining registered conditions E3, E4, E6, E8 plus OOF folds.

Follows CP-03-Experiment-Protocol.md. Validation only: the test split is neither
needed, read nor scored here. Aggregate results are separated from private
row-level outputs. Not a clinical tool.
"""
import argparse, copy, hashlib, json, math, os, random, re, sys, time, traceback
from collections import Counter
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from prostack_mh import cp06_real_cpu as real
from prostack_mh.config import ContractError
from prostack_mh.cp06_metrics import binary_summary
from prostack_mh.preprocessing import clean_text

SEEDS = (42, 123, 456)
FOLDS = 5
MODELS = {
    "E4": {"name": "RoBERTa-base", "branch": "roberta", "repo": "FacebookAI/roberta-base",
           "revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
           "sha256": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
           "dropout_key": "classifier_dropout"},
    "E8": {"name": "DistilRoBERTa-base", "branch": "distilroberta", "repo": "distilbert/distilroberta-base",
           "revision": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
           "sha256": "2b11ca9cf3d2cbb44cc1a93ad96aedc2894231ae6e33e2d2268c3d7b1ff97663",
           "dropout_key": "classifier_dropout"},
    "E6": {"name": "DistilBERT-base-uncased", "branch": None, "repo": "distilbert/distilbert-base-uncased",
           "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
           "sha256": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
           "dropout_key": "seq_classif_dropout"},
}
NOT_RUN = {
    "E5": "DeBERTa-base: pinned revision has no safetensors weights; project policy forbids pickle weights",
    "E7": "MentalBERT: gated access conditions not accepted and no immutable revision pinned",
}
PROTOCOL = {
    "protocol": "cp06-kaggle-v1", "epochs": 30, "micro_batch": 8, "accumulation": 2, "max_length": 320,
    "lr": 2e-5, "weight_decay": 0.01, "warmup_ratio": 0.1, "label_smoothing": 0.05,
    "head_dropout": 0.2, "clip": 1.0, "precision": "fp16", "inner_selection": 0.15,
    "bilstm": {"vocab": 50000, "embed": 128, "hidden": 128, "layers": 2, "dropout": 0.2, "lr": 1e-3,
               "batch": 16, "weight_decay": 0.01, "clip": 1.0, "label_smoothing": 0.0, "precision": "fp32"},
    "models": {k: [v["repo"], v["revision"]] for k, v in MODELS.items()},
}


def fingerprint(cfg):
    core = {"protocol": {**PROTOCOL, "epochs": cfg["epochs"]}, "data": cfg["data"],
            "pins": {s: real.PINS[s][2] for s in ("train", "val")} if cfg["data"] == "real" else "synthetic"}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)); os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- data
def load_real(data_dir):
    """CP-02/CP-06 preparation from train+validation only. The test file is not required."""
    payloads = {}
    for split in ("train", "val"):
        pin = real.PINS[split]
        payload = (Path(data_dir) / pin[0]).read_bytes()
        real._verify_payload(payload, pin)
        payloads[split] = payload
    kept, audit = real._lexical_quarantine(real._parse_train_validation(payloads))
    if (audit["qualifying_shingle_pairs"], audit["conflicting_shingle_pairs"], audit["cross_split_shingle_pairs"],
            audit["mixed_groups"], audit["rows_removed"]) != (7, 5, 0, 2, 6):
        raise ContractError("Deduplication differs from the frozen CP-02 audit; stop")
    train, val = (sorted((r for r in kept if r.split == s), key=lambda r: r.key) for s in ("train", "val"))
    if Counter(r.label for r in train) != {0: 2419, 1: 2447} or Counter(r.label for r in val) != {0: 248, 1: 248}:
        raise ContractError("Prepared split counts differ from preregistration")
    return train, val


def load_synthetic(n_train=120, n_val=24):
    """Invented fantasy-object text with arbitrary labels: tests plumbing only."""
    rng = random.Random(7)
    words = ("amber lantern copper teapot velvet kite marble owl silver ladder paper comet wooden harp "
             "glass orchard tin whistle cloud bakery moss compass").split()
    rows = {"train": [], "val": []}
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            label = i % 2 if i % 9 else 0
            rows[split].append(real.PrivateRow(f"synthetic-{split}-{i:04d}", " ".join(rng.choices(words, k=5)),
                               " ".join(rng.choices(words, k=rng.randint(10, 60))), label, split))
    return rows["train"], rows["val"]


class Data:
    def __init__(self, cfg):
        train, val = load_real(cfg["data_dir"]) if cfg["data"] == "real" else load_synthetic()
        self.rows = {"train": train, "val": val}
        self.pairs = {}
        for s, rows in self.rows.items():
            pairs = [(clean_text(r.title), clean_text(r.body)) for r in rows]
            if any(not t or not b for t, b in pairs):
                raise ContractError("A field became empty after sanitization; stop")
            self.pairs[s] = pairs
        self.y = {s: np.array([r.label for r in rows]) for s, rows in self.rows.items()}
        self.keys = {s: np.array([r.key for r in rows]) for s, rows in self.rows.items()}
        if len(set(self.keys["train"]) | set(self.keys["val"])) != len(train) + len(val):
            raise ContractError("Record keys overlap between splits")


def balance(indices, y, seed):
    """Same rule as the E1/E2 runner: upsample the minority to the majority count, then shuffle."""
    buckets = [[int(i) for i in indices if y[i] == c] for c in (0, 1)]
    if not all(buckets):
        raise ContractError("Both classes required")
    rng = random.Random(seed); target = max(map(len, buckets)); out = []
    for b in buckets:
        out.extend(b + rng.choices(b, k=target - len(b)))
    rng.shuffle(out)
    return out


def split_for(job, data):
    """Returns (fit, selection split name, selection idx, oof idx). Both branches share all of it."""
    y, seed = data.y["train"], job["seed"]
    n = len(y)
    if job["fold"] is None:
        return balance(range(n), y, seed), "val", np.arange(len(data.y["val"])), None
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(n), y))
    rest, oof = folds[job["fold"]]
    fit, sel = train_test_split(rest, test_size=PROTOCOL["inner_selection"], stratify=y[rest],
                                random_state=seed * 100 + job["fold"])
    a, b, c = set(fit.tolist()), set(sel.tolist()), set(oof.tolist())
    if a & b or a & c or b & c or len(a | b | c) != n:
        raise ContractError("Fold leakage or missing record")
    return balance(sorted(a), y, 1_000_000 + seed * 100 + job["fold"]), "train", np.sort(sel), np.sort(oof)


# ---------------------------------------------------------------- jobs
def job_list(seeds=SEEDS):
    jobs = []
    for s in seeds:
        jobs += [{"cond": c, "seed": s, "fold": None} for c in ("E4", "E8", "E6", "E3")]
        jobs += [{"cond": c, "seed": s, "fold": k} for k in range(FOLDS) for c in ("E4", "E8")]
    return jobs


def job_id(j):
    return f"{j['cond']}-s{j['seed']}-" + ("final" if j["fold"] is None else f"fold{j['fold']}")


def init_seed(j):
    fold = 9 if j["fold"] is None else j["fold"]
    return 2_000_000 + j["seed"] * 100 + fold * 10 + int(j["cond"][1:])


# ---------------------------------------------------------------- models
class Transformer:
    def __init__(self, cond, models_dir):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.spec, self.path = MODELS[cond], str(Path(models_dir) / cond)
        self.tok = AutoTokenizer.from_pretrained(self.path, use_fast=True, local_files_only=True)
        self._cls = AutoModelForSequenceClassification
        p = PROTOCOL
        self.micro, self.accum, self.lr, self.wd = p["micro_batch"], p["accumulation"], p["lr"], p["weight_decay"]
        self.clip, self.smooth, self.fp16, self.warm = p["clip"], p["label_smoothing"], True, p["warmup_ratio"]

    def build(self):
        return self._cls.from_pretrained(
            self.path, num_labels=2, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            id2label={0: "anxiety", 1: "depression"}, label2id={"anxiety": 0, "depression": 1},
            **{self.spec["dropout_key"]: PROTOCOL["head_dropout"]})

    def encode(self, pairs):
        t, b = [p[0] for p in pairs], [p[1] for p in pairs]
        enc = self.tok(t, b, truncation="longest_first", max_length=PROTOCOL["max_length"])
        ids = enc["input_ids"]
        full = self.tok(t, b, truncation=False, verbose=False)["input_ids"]
        return ids, np.array([len(f) > len(i) for f, i in zip(full, ids)])

    def forward(self, model, seqs, device):
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.tok.pad_token_id); mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
        return model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits


class BiLSTMNet(nn.Module):
    def __init__(self, vocab):
        super().__init__(); c = PROTOCOL["bilstm"]
        self.emb = nn.Embedding(vocab, c["embed"], padding_idx=0)
        self.rnn = nn.LSTM(c["embed"], c["hidden"], c["layers"], batch_first=True, bidirectional=True, dropout=c["dropout"])
        self.drop = nn.Dropout(c["dropout"]); self.head = nn.Linear(2 * c["hidden"], 2)

    def forward(self, ids, lengths):
        x = nn.utils.rnn.pack_padded_sequence(self.emb(ids), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(x)
        return self.head(self.drop(torch.cat([h[-2], h[-1]], 1)))


class BiLSTM:
    """Word-level baseline. ids: 0 pad, 1 unknown, 2 field separator. Vocabulary from training posts only."""
    def __init__(self, train_pairs):
        c = PROTOCOL["bilstm"]
        counts = Counter(w for p in train_pairs for f in p for w in self._words(f))
        top = sorted(counts, key=lambda w: (-counts[w], w))[:c["vocab"] - 3]
        self.vocab = {w: i + 3 for i, w in enumerate(top)}
        self.micro, self.accum, self.lr, self.wd = c["batch"], 1, c["lr"], c["weight_decay"]
        self.clip, self.smooth, self.fp16, self.warm = c["clip"], c["label_smoothing"], False, None

    @staticmethod
    def _words(text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def build(self):
        return BiLSTMNet(len(self.vocab) + 3)

    def encode(self, pairs):
        out, trunc = [], []
        for t, b in pairs:
            t, b = ([self.vocab.get(w, 1) for w in self._words(f)] for f in (t, b))
            total, limit = len(t) + len(b), PROTOCOL["max_length"] - 1
            while len(t) + len(b) > limit:
                (t if len(t) > len(b) else b).pop()
            out.append(t + [2] + b); trunc.append(total > limit)
        return out, np.array(trunc)

    def forward(self, model, seqs, device):
        lengths = torch.tensor([len(s) for s in seqs])
        ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        return model(ids.to(device), lengths)


def seed_all(s):
    random.seed(s); np.random.seed(s % 2**32); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_optim(net, model, updates):
    skip = lambda n, p: p.ndim < 2 or n.endswith("bias")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in named if not skip(n, p)], "weight_decay": net.wd},
        {"params": [p for n, p in named if skip(n, p)], "weight_decay": 0.0}], lr=net.lr)
    warm = 0 if net.warm is None else math.ceil(net.warm * updates)
    def f(step):
        if net.warm is None: return 1.0
        return step / max(1, warm) if step < warm else max(0.0, (updates - step) / max(1, updates - warm))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_group(net, model, opt, sched, scaler, seqs, labels, device):
    """One optimizer update; loss is the mean over every example in the update."""
    amp = net.fp16 and device.type == "cuda"
    total = 0.0
    for i in range(0, len(seqs), net.micro):
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = net.forward(model, seqs[i:i + net.micro], device)
        y = torch.tensor(labels[i:i + net.micro], device=device)
        loss = nn.functional.cross_entropy(logits.float(), y, label_smoothing=net.smooth, reduction="sum") / len(seqs)
        scaler.scale(loss).backward()
        total += loss.item()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), net.clip)
    before = scaler.get_scale()
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    skipped = scaler.get_scale() < before
    if not skipped:
        sched.step()
    return total, skipped


@torch.no_grad()
def predict(net, model, seqs, device):
    model.eval(); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); out = np.zeros((len(seqs), 2), np.float32)
    for i in range(0, len(order), 32):
        idx = order[i:i + 32]
        with torch.autocast(device.type, dtype=torch.float16, enabled=net.fp16 and device.type == "cuda"):
            z = net.forward(model, [seqs[j] for j in idx], device)
        out[idx] = z.float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ContractError("Non-finite logits")
    return out


def softmax(z):
    z = z.astype(np.float64); e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------- one fit
def run_job(job, cfg, data, device, log):
    """Returns 'done' or 'paused'. Resumes from state.pt when present."""
    from safetensors.torch import save_file
    jid = job_id(job); jdir = Path(cfg["state_dir"]) / "jobs" / jid; jdir.mkdir(parents=True, exist_ok=True)
    net = BiLSTM(data.pairs["train"]) if job["cond"] == "E3" else Transformer(job["cond"], cfg["models_dir"])
    fit, sel_split, sel, oof = split_for(job, data)
    enc, trunc = {}, {}
    for s in ("train", "val"):
        enc[s], trunc[s] = net.encode(data.pairs[s])
    y = data.y["train"]; sel_y = data.y[sel_split][sel]; sel_x = [enc[sel_split][i] for i in sel]
    eff = net.micro * net.accum; epochs = cfg["epochs"]; per_epoch = math.ceil(len(fit) / eff)

    seed_all(init_seed(job))
    model = net.build().to(device)
    opt, sched = make_optim(net, model, per_epoch * epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=net.fp16 and device.type == "cuda")
    start, history, best, best_state, seconds, skipped = 0, [], None, None, 0.0, 0
    state_file = jdir / "state.pt"
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]) if st["scaler"] else None
        start, history, best, best_state = st["epoch"], st["history"], st["best"], st["best_state"]
        seconds, skipped = st["seconds"], st["skipped"]
        log(f"{jid}: resumed after epoch {start}")
        del st

    def save_state(epoch):
        tmp = state_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "best": best,
                    "best_state": best_state, "seconds": seconds, "skipped": skipped}, tmp)
        os.replace(tmp, state_file)
        write_json(jdir / "progress.json", {"epoch": epoch})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    last_save, epoch_time, ran = time.time(), 0.0, 0
    for epoch in range(start, epochs):
        limit = cfg.get("pause_after_epochs")
        if (limit and ran >= limit) or time.time() + 1.3 * epoch_time + 90 > cfg["deadline"]:
            save_state(epoch); log(f"{jid}: paused after epoch {epoch}/{epochs}"); return "paused"
        t0 = time.time()
        # Per-epoch seeding makes a resumed run follow the same data order and dropout stream.
        order = list(fit); random.Random(3_000_000 + job["seed"] * 1000 + (job["fold"] if job["fold"] is not None else 9) * 100 + epoch).shuffle(order)
        seed_all(init_seed(job) * 100 + epoch); model.train(); tot = 0.0
        for i in range(0, len(order), eff):
            idx = order[i:i + eff]
            loss, sk = train_group(net, model, opt, sched, scaler, [enc["train"][j] for j in idx], y[idx].tolist(), device)
            tot += loss * len(idx); skipped += int(sk)
        z = predict(net, model, sel_x, device); p = softmax(z)
        pred = (p[:, 1] > p[:, 0]).astype(int)
        ce = float(-np.log(np.clip(p[np.arange(len(sel_y)), sel_y], 1e-12, 1)).mean())
        f1 = float(f1_score(sel_y, pred, average="macro", zero_division=0))
        history.append({"epoch": epoch + 1, "train_loss": tot / len(order), "selection_loss": ce,
                        "selection_macro_f1": f1, "selection_accuracy": float((pred == sel_y).mean())})
        # Best macro F1; ties go to lower cross entropy, then the earliest epoch.
        if best is None or (f1, -ce) > (best["f1"], -best["loss"]):
            best = {"epoch": epoch + 1, "f1": f1, "loss": ce}; best_state = cpu_state(model)
        epoch_time = time.time() - t0; seconds += epoch_time; ran += 1
        shown = f"selection F1 {f1:.4f}, " if cfg["data"] == "real" else ""
        log(f"{jid}: epoch {epoch + 1}/{epochs}, {shown}{epoch_time:.0f}s")
        if time.time() - last_save > 900 and epoch + 1 < epochs:
            save_state(epoch + 1); last_save = time.time()

    model.load_state_dict(best_state); model.to(device)
    weights = jdir / "model.safetensors"
    save_file({k: v.contiguous() for k, v in best_state.items()}, str(weights))
    weight_hash = sha256_file(weights)
    private = Path(cfg["state_dir"]) / "private"; private.mkdir(exist_ok=True)
    out = {"job": jid, **job, "status": "completed", "data": cfg["data"], "selected_epoch": best["epoch"],
           "history": history, "fit_seconds": seconds, "training_presentations": len(fit),
           "training_support": {str(c): int((y[fit] == c).sum()) for c in (0, 1)},
           "unique_training_rows": len(set(fit)), "skipped_fp16_updates": skipped, "weights_sha256": weight_hash,
           "truncation_rate": {s: {str(c): float(trunc[s][data.y[s] == c].mean()) for c in (0, 1)} for s in ("train", "val")},
           "peak_gpu_mib": round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
           "runtime": runtime(device)}
    split, idx = ("train", oof) if oof is not None else ("val", np.arange(len(data.y["val"])))
    z = predict(net, model, [enc[split][i] for i in idx], device); p = softmax(z)
    np.savez(private / f"{jid}-{'oof' if oof is not None else 'val'}.npz", keys=data.keys[split][idx],
             labels=data.y[split][idx], logits=z, probs=p)
    if oof is None:
        out["split"] = "validation"
        out["metrics"] = binary_summary(data.y["val"].tolist(), [int(a) for a in (p[:, 1] > p[:, 0])],
                                        [float(v) for v in p[:, 1]], score_kind="probability")
    else:
        out["split"] = "oof (features for CP-07; not a reported score)"
        weights.unlink()   # only the hash is needed once held-out predictions exist
    write_json(jdir / "result.json", out)
    state_file.unlink(missing_ok=True); (jdir / "progress.json").unlink(missing_ok=True)
    return "done"


def runtime(device):
    pk = {}
    for n in ("torch", "transformers", "tokenizers", "safetensors", "scikit-learn", "numpy"):
        try: pk[n] = version(n)
        except PackageNotFoundError: pk[n] = None
    return {"python": sys.version.split()[0], "packages": pk, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}


# ---------------------------------------------------------------- commands
def get_device(cfg):
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if cfg.get("allow_cpu"):
        return torch.device("cpu")
    raise ContractError("No GPU. In Kaggle choose Settings > Accelerator > GPU T4 x2")


def worker(cfg):
    who = os.environ.get("CP06_WORKER", "0")
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')} gpu{who}] {m}", flush=True)
    device = get_device(cfg); data = Data(cfg)
    claims = Path(cfg["claims_dir"]); claims.mkdir(parents=True, exist_ok=True)
    for job in cfg["jobs"]:
        jid = job_id(job); jdir = Path(cfg["state_dir"]) / "jobs" / jid
        if (jdir / "result.json").exists():
            continue
        if time.time() + 300 > cfg["deadline"]:
            log("time budget reached; no new fits started"); return
        try:
            (claims / jid).mkdir()
        except FileExistsError:
            continue
        log(f"{jid}: starting")
        try:
            status = run_job(job, cfg, data, device, log)
        except Exception as exc:   # keep evidence of the failure without printing post text
            where = traceback.extract_tb(exc.__traceback__)[-1]
            jdir.mkdir(parents=True, exist_ok=True)
            with open(jdir / "failures.jsonl", "a") as f:
                f.write(json.dumps({"time": time.time(), "type": type(exc).__name__, "at": f"{Path(where.filename).name}:{where.lineno}"}) + "\n")
            log(f"{jid}: FAILED {type(exc).__name__} at {Path(where.filename).name}:{where.lineno}")
            if isinstance(exc, torch.cuda.OutOfMemoryError): log("Batch size was not changed automatically; that needs a recorded protocol decision")
            torch.cuda.empty_cache() if device.type == "cuda" else None
            continue
        if status == "done": log(f"{jid}: finished")
        else: return
    log("no unclaimed fits left")


def fetch(cfg):
    from huggingface_hub import snapshot_download
    for cond, m in MODELS.items():
        path = Path(cfg["models_dir"]) / cond
        snapshot_download(m["repo"], revision=m["revision"], local_dir=path,
                          allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.*", "merges.txt"])
        if sha256_file(path / "model.safetensors") != m["sha256"]:
            raise ContractError(f"{m['repo']}: weights do not match the pinned hash; stop")
        print(f"{m['name']}: downloaded, hash verified", flush=True)


def bench(cfg, conds):
    """Worst case: every sequence is the full 320 random tokens."""
    device = get_device(cfg)
    for cond in conds:
        seed_all(1); net = Transformer(cond, cfg["models_dir"]); model = net.build().to(device).train()
        opt, sched = make_optim(net, model, 1000); scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        rng = random.Random(1); hi = len(net.tok) - 1; n = cfg.get("bench_updates", 40); t0 = None
        for i in range(n + 5):
            if i == 5: t0 = time.time()
            train_group(net, model, opt, sched, scaler, [[rng.randint(10, hi) for _ in range(PROTOCOL["max_length"])] for _ in range(16)], [0, 1] * 8, device)
        sec = (time.time() - t0) / n
        write_json(Path(cfg["bench_dir"]) / f"{cond}.json", {"seconds_per_update": sec,
                   "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None})
        print(f"{MODELS[cond]['name']}: {sec:.2f}s per update at full length", flush=True)
        del model, opt, sched; torch.cuda.empty_cache() if device.type == "cuda" else None


def summarize(cfg):
    """Aggregate-only report. No record keys, text or per-post scores."""
    if cfg["data"] != "real":
        raise ContractError("Synthetic runs never produce a results file")
    state = Path(cfg["state_dir"]); runs, folds = [], []
    for job in job_list():
        f = state / "jobs" / job_id(job) / "result.json"
        r = read_json(f) if f.exists() else {**job, "job": job_id(job), "status": "in_progress" if (f.parent / "state.pt").exists() else "failed" if (f.parent / "failures.jsonl").exists() else "not_run"}
        (runs if job["fold"] is None else folds).append(r)
    summary = {}
    for cond in ("E3", "E4", "E6", "E8"):
        ok = [r for r in runs if r["cond"] == cond and r["status"] == "completed"]
        summary[cond] = {"completed_seeds": [r["seed"] for r in ok]}
        for m in ("accuracy", "macro_f1", "macro_roc_auc", "macro_average_precision"):
            v = [r["metrics"][m] for r in ok]
            summary[cond][m] = {"mean": float(np.mean(v)) if v else None, "sample_sd": float(np.std(v, ddof=1)) if len(v) == 3 else None}
    coverage = {}
    for s in SEEDS:
        for c in ("E4", "E8"):
            files = [state / "private" / f"{c}-s{s}-fold{k}-oof.npz" for k in range(FOLDS)]
            have = [np.load(f)["keys"] for f in files if f.exists()]
            keys = np.concatenate(have).tolist() if have else []
            full = len(have) == FOLDS and len(keys) == len(set(keys)) == 4866
            if len(have) == FOLDS and not full:
                raise ContractError("OOF coverage is not exactly once per training post")
            coverage[f"{c}-s{s}"] = {"folds": len(have), "rows": len(keys), "complete": full}
    done = all(r["status"] == "completed" for r in runs + folds)
    return {"checkpoint": "CP-06 GPU validation", "status": "complete except unavailable baselines" if done else "partial",
            "dataset": "Dataset A (alternative benchmark)", "split": "validation, 496 posts", "test_rows_scored": 0,
            "test_file_used": False, "fingerprint": fingerprint(cfg), "protocol": PROTOCOL, "summary": summary,
            "final_fits": runs, "fold_fits": folds, "oof_coverage": coverage, "not_run": NOT_RUN,
            "notice": "Validation scores also selected the epoch, so they are optimistic. Not test results, not comparable to the paper's scores, no author-disjoint guarantee, not for diagnosis."}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fetch", "bench", "worker", "summary"])
    ap.add_argument("--config", required=True); ap.add_argument("--conds", nargs="*", default=[])
    a = ap.parse_args(); cfg = read_json(a.config)
    try:
        if a.cmd == "fetch": fetch(cfg)
        elif a.cmd == "bench": bench(cfg, a.conds)
        elif a.cmd == "worker": worker(cfg)
        else: write_json(cfg["results_file"], summarize(cfg))
    except ContractError as exc:
        raise SystemExit(f"STOPPED: {exc}")


if __name__ == "__main__":
    main()
