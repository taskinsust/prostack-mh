"""CP-09: post-hoc explanation audit of the frozen seed-42 ProStack-MH stack (CP-03 architecture, section 5).

1. Whole-stack SHAP on a fixed random sample of 20 test posts per class.
2. A separate GoEmotions summary of all 496 test posts.
Neither changes a model or a prediction. Real-text output is aggregate; token-level output exists
only for the invented examples below. Attributions describe this model under masking, not causes or symptoms.
"""
import re
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import cp06_kaggle as cp06
import cp08_test as cp08
from prostack_mh.config import ContractError
from prostack_mh.preprocessing import clean_text

SEED, PER_CLASS, PERMUTATIONS, TOLERANCE, MIN_POSTS = 42, 20, 8, 1e-3, 10
EMOTION = {"repo": "SamLowe/roberta-base-go_emotions", "revision": "d75048347613a25d77de8cf6412eaae9fa7b26be",
           "sha256": "84d6d338b4cf63f0ed3c990a0ce748d32d1d2965c072f4645accaa71af3888c0"}
# Invented by the project for display. Not taken or adapted from any dataset.
EXAMPLES = [
    ("Exam week again", "My anxiety is through the roof before exams. My heart races, my hands shake and I keep checking my notes at 3am even though I know them."),
    ("Everything feels grey", "I have felt depressed for months. I stopped painting, I sleep most of the day and nothing seems worth getting up for."),
    ("Phone calls", "I rehearse every phone call ten times and still hang up before anyone answers. What if I say the wrong thing? My stomach is in knots all morning."),
    ("Stopped caring", "I used to love cooking for friends. Now the dishes pile up, I cancel every plan and I cannot remember the last time I enjoyed anything."),
]


def groups_for(nets, pair):
    """Shared source spans. Returns encodings and [(field, start, end, {branch: token positions})]."""
    encs, spans = {}, []
    for b, net in nets.items():
        e = net.tok(pair[0], pair[1], truncation="longest_first", max_length=cp06.PROTOCOL["max_length"], return_offsets_mapping=True)
        encs[b] = e["input_ids"]
        for pos, (sid, (a, z)) in enumerate(zip(e.sequence_ids(0), e["offset_mapping"])):
            if sid is None: continue
            if not 0 <= a <= z <= len(pair[sid]): raise ContractError("Invalid token offset")
            spans.append((sid, a, max(z, a + 1), b, pos))
    out = []
    for f, a, z, b, pos in sorted(spans, key=lambda s: s[:3]):
        if out and out[-1][0] == f and a < out[-1][2]:
            out[-1][2] = max(out[-1][2], z)
        else:
            out.append([f, a, z, {k: [] for k in nets}])
        out[-1][3][b].append(pos)
    covered = {b: sum(len(g[3][b]) for g in out) for b in nets}
    if any(covered[b] != sum(s[3] == b for s in spans) for b in nets): raise ContractError("Token lost while grouping")
    return encs, out


class StackScorer:
    """g(mask): depression probability of the frozen stack with excluded spans replaced by the mask token."""
    def __init__(self, frozen):
        self.f, self.nets = frozen, {b: frozen.net[b] for b in ("E4", "E8")}
        self.models = {}
        for b in self.nets:
            m = self.nets[b].build(); m.load_state_dict(load_file(str(frozen.state / "jobs" / f"{b}-s{SEED}-final" / "model.safetensors")))
            self.models[b] = m.to(frozen.device).eval()

    @torch.no_grad()
    def __call__(self, encs, groups, masks, batch=64):
        masks = np.asarray(masks).astype(bool); z = {}
        for b in self.nets:
            base = torch.tensor(encs[b], device=self.f.device); n = len(groups)
            owner = np.full(len(encs[b]), n)
            for i, g in enumerate(groups): owner[g[3][b]] = i
            keep = np.hstack([masks, np.ones((len(masks), 1), bool)])[:, owner]; out = []
            for i in range(0, len(masks), batch):
                k = torch.tensor(keep[i:i + batch], device=self.f.device)
                ids = torch.where(k, base, torch.tensor(self.nets[b].tok.mask_token_id, device=self.f.device))
                with torch.autocast(self.f.device.type, dtype=torch.float16, enabled=self.f.device.type == "cuda"):
                    out.append(self.models[b](input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().cpu().numpy())
            z[b, SEED] = np.concatenate(out)
        return self.f.combine(z, SEED)["E11"]


def explain(scorer, pair, reference):
    import shap
    encs, groups = groups_for(scorer.nets, pair); n = len(groups); calls = [0]
    def g(m):
        calls[0] += len(m); return scorer(encs, groups, m)
    ends = scorer(encs, groups, np.array([np.zeros(n), np.ones(n)]))
    ex = shap.PermutationExplainer(g, shap.maskers.Independent(np.zeros((1, n)), max_samples=1), seed=SEED)
    phi = ex(np.ones((1, n)), max_evals=PERMUTATIONS * (2 * n + 1), batch_size=256, silent=True).values[0]
    return {"groups": groups, "phi": phi, "base": float(ends[0]), "full": float(ends[1]), "evaluations": calls[0],
            "residual": float(ends[1] - ends[0] - phi.sum()), "reference_gap": float(abs(ends[1] - reference))}


def word_values(pair, r):
    """Attribution summed over whole words: {(field, start): (word, value)}."""
    out = {}
    for f in (0, 1):
        words = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"\w+", pair[f])]
        for (gf, a, z, _), v in zip(r["groups"], r["phi"]):
            if gf != f: continue
            for s, e, w in words:
                if a < e and z > s:
                    out[f, s] = (w, out.get((f, s), (w, 0.0))[1] + float(v)); break
    return out


def stats(v):
    v = np.asarray(v, float)
    return {"n": len(v), "mean": float(v.mean()) if len(v) else None, "median": float(np.median(v)) if len(v) else None}


def shap_audit(frozen, rows, limit_seconds):
    scorer = StackScorer(frozen); y = np.array([r.label for r in rows]); rng = np.random.default_rng(SEED)
    chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False) for c in (0, 1)]))
    pairs = [cp08.pairs_of([rows[i]])[0] for i in chosen]
    ref = lambda ps: frozen.combine(frozen.logits(("E4", "E8"), ps), SEED)["E11"]
    reference, start, done, skipped = ref(pairs), time.time(), [], []
    for i, pair, p in zip(chosen, pairs, reference):
        if time.time() - start > limit_seconds: skipped.append("time budget"); continue
        r = explain(scorer, pair, p)
        if abs(r["residual"]) > TOLERANCE or r["reference_gap"] > 0.01: skipped.append("tolerance"); continue
        done.append((int(y[i]), int(p > 0.5), pair, r))
        if len(done) % 10 == 0: print(f"SHAP: {len(done)} posts, {time.time() - start:.0f}s", flush=True)
    per_post, words = [], {}
    for label, pred, pair, r in done:
        phi = r["phi"]; field = np.array([g[0] for g in r["groups"]]); w = word_values(pair, r)
        total = sum(abs(v) for _, v in w.values()) or 1.0
        cat = [v for t, v in w.values() if cp08.SHORTCUT.fullmatch(t)]
        per_post.append({"label": label, "pred": pred, "title_mean_abs": np.abs(phi[field == 0]).mean() if (field == 0).any() else np.nan,
                         "body_mean_abs": np.abs(phi[field == 1]).mean() if (field == 1).any() else np.nan, "positive": (phi > 0).mean(),
                         "has_category_word": bool(cat), "category_share": sum(map(abs, cat)) / total, "category_word_fraction": len(cat) / max(1, len(w))})
        for t in {t for t, _ in w.values()}:
            words.setdefault(t, []).append(np.mean([v for u, v in w.values() if u == t]))
    def block(sel):
        c = [q for q in per_post if sel(q)]; h = [q for q in c if q["has_category_word"]]
        return {"posts": len(c), "title_mean_abs_attribution": stats([q["title_mean_abs"] for q in c if q["title_mean_abs"] == q["title_mean_abs"]]),
                "body_mean_abs_attribution": stats([q["body_mean_abs"] for q in c if q["body_mean_abs"] == q["body_mean_abs"]]),
                "share_of_spans_favouring_depression": stats([q["positive"] for q in c]), "posts_with_category_words": len(h),
                "category_word_share_of_attribution": stats([q["category_share"] for q in h]), "category_words_as_share_of_words": stats([q["category_word_fraction"] for q in h])}
    common = sorted(({"word": t, "posts": len(v), "mean_attribution": float(np.mean(v)), "mean_abs_attribution": float(np.mean(np.abs(v)))}
                     for t, v in words.items() if len(v) >= MIN_POSTS and t.isalpha()), key=lambda d: -d["mean_abs_attribution"])
    report = {"sampled_posts": len(chosen), "explained_posts": len(done), "not_explained": {k: skipped.count(k) for k in set(skipped)}, "stack_seed": SEED,
              "permutations": PERMUTATIONS, "evaluations": int(sum(r["evaluations"] for *_, r in done)), "seconds": time.time() - start,
              "max_abs_residual": max((abs(r["residual"]) for *_, r in done), default=None), "max_reference_gap": max((r["reference_gap"] for *_, r in done), default=None),
              "correct_predictions": sum(a == b for a, b, *_ in done), "base_value": stats([r["base"] for *_, r in done]),
              "all": block(lambda q: True), "true_anxiety": block(lambda q: q["label"] == 0), "true_depression": block(lambda q: q["label"] == 1),
              f"words_in_at_least_{MIN_POSTS}_posts": common, "reading": "Positive values push towards the depression forum, negative towards the anxiety forum, relative to a fully masked post."}
    shown = []
    ex_pairs = [(clean_text(t), clean_text(b)) for t, b in EXAMPLES]
    for pair, p in zip(ex_pairs, ref(ex_pairs)):
        r = explain(scorer, pair, p); z = {b: cp06.softmax(scorer_logits(frozen, b, pair))[0] for b in ("E4", "E8")}
        shown.append({"title": pair[0], "body": pair[1], "provenance": "invented by the project", "depression_probability": float(p), "roberta_depression": float(z["E4"][1]),
                      "distilroberta_depression": float(z["E8"][1]), "base_value": r["base"], "additivity_residual": r["residual"],
                      "words": [{"field": ("title", "body")[f], "start": s, "word": pair[f][s:s + len(w)], "value": v} for (f, s), (w, v) in sorted(word_values(pair, r).items())]})
    return report, shown


def scorer_logits(frozen, b, pair):
    return frozen.logits((b,), [pair])[b, SEED]


@torch.no_grad()
def emotion_audit(frozen, rows, path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, use_safetensors=True, dtype=torch.float32).to(frozen.device).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if len(names) != 28: raise ContractError("Expected 28 emotion labels")
    pairs = cp08.pairs_of(rows); y = np.array([r.label for r in rows]); out = []
    pred = (frozen.combine(frozen.logits(("E4", "E8"), pairs), SEED)["E11"] > 0.5).astype(int)
    for i in range(0, len(pairs), 32):
        e = tok([t + "\n\n" + b for t, b in pairs[i:i + 32]], truncation=True, max_length=320, padding=True, return_tensors="pt").to(frozen.device)
        out.append(torch.sigmoid(model(**e).logits.float()).cpu().numpy())
    s = np.concatenate(out)
    group = lambda m: {"posts": int(m.sum()), "emotions": {n: {"mean_score": float(s[m, j].mean()), "share_above_0.5": float((s[m, j] > 0.5).mean())} for j, n in enumerate(names)} if m.any() else {}}
    return {"model": EMOTION, "threshold": 0.5, "by_predicted_category": {"anxiety": group(pred == 0), "depression": group(pred == 1)},
            "by_true_category": {"anxiety": group(y == 0), "depression": group(y == 1)},
            "reading": "Uncertain model-generated labels. Not a psychological assessment, and never an input to the stack."}


def fetch_emotion(path):
    from huggingface_hub import snapshot_download
    snapshot_download(EMOTION["repo"], revision=EMOTION["revision"], local_dir=path, allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.json", "merges.txt", "special_tokens_map.json"])
    if cp06.sha256_file(Path(path) / "model.safetensors") != EMOTION["sha256"]: raise ContractError("Emotion model does not match its pinned hash")


def run(cfg, pins):
    import shap
    device = cp06.get_device(cfg); cfg = {**cfg, "seeds": [SEED]}
    data = cp06.Data({"data": "real", "data_dir": cfg["data_dir"]}); frozen = cp08.Frozen(cfg, pins, data, device); frozen.check_validation()
    rows = cp08.load_test(cfg["data_dir"], data.rows["train"] + data.rows["val"])
    report, shown = shap_audit(frozen, rows, cfg.get("shap_seconds", 3 * 3600))
    out = {"checkpoint": "CP-09 explanation audit", "dataset": "Dataset A test split (already used in CP-08)", "shap": report, "emotions": emotion_audit(frozen, rows, cfg["emotion_dir"]),
           "runtime": {**cp06.runtime(device), "shap": shap.__version__}, "notice": "Post-hoc description of one frozen model. Not causal, not clinical, and not used to change any model."}
    cp06.write_json(cfg["results_file"], out); cp06.write_json(cfg["examples_file"], {"notice": "Invented text, not real posts. Scores are forum-category predictions, not diagnoses.", "examples": shown})
    return out, shown


def show(out, shown):
    s = out["shap"]; print(f"\nSHAP: {s['explained_posts']} of {s['sampled_posts']} posts, {s['evaluations']} evaluations, {s['seconds']:.0f}s, max residual {s['max_abs_residual']:.1e}, max gap {s['max_reference_gap']:.1e}, {s['correct_predictions']} correct")
    for k in ("all", "true_anxiety", "true_depression"):
        b = s[k]; f = lambda q: "-" if b[q]["mean"] is None else f"{b[q]['mean']:.4f}"
        print(f"  {k:<16} title {f('title_mean_abs_attribution')} body {f('body_mean_abs_attribution')} | {b['posts_with_category_words']}/{b['posts']} posts have category words: {f('category_word_share_of_attribution')} of attribution from {f('category_words_as_share_of_words')} of words")
    print("  Common words:", ", ".join(f"{w['word']} {w['mean_attribution']:+.3f} ({w['posts']})" for w in s[f"words_in_at_least_{MIN_POSTS}_posts"][:15]))
    e = out["emotions"]["by_predicted_category"]; a, d = e["anxiety"], e["depression"]
    print(f"\nEmotions by predicted forum (anxiety {a['posts']}, depression {d['posts']}): mean score, share above 0.5")
    for n in [] if not (a["posts"] and d["posts"]) else sorted(a["emotions"], key=lambda n: -max(a["emotions"][n]["mean_score"], d["emotions"][n]["mean_score"]))[:10]:
        print(f"  {n:<16} " + "   ".join(f"{g['emotions'][n]['mean_score']:.3f} {100 * g['emotions'][n]['share_above_0.5']:5.1f}%" for g in (a, d)))
    print("\nInvented examples:")
    for x in shown: print(f"  {x['title']}: depression {x['depression_probability']:.3f}; top " + ", ".join(f"{w['word']} {w['value']:+.3f}" for w in sorted(x["words"], key=lambda w: -abs(w["value"]))[:6]))
