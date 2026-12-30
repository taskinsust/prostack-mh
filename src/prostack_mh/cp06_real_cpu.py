"""CP-06 owner-directed local Dataset A validation only.

Pinned author release, no raw-text export, no test parsing or scoring. The
explicit acknowledgement records research-only scope, NOT a verified license.
This is distinct from CP-04's synthetic-only mode. Never use as clinical advice.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter
import unicodedata
import warnings

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .config import ContractError
from .cp06_metrics import binary_summary
from .preprocessing import clean_text

PINS = {
    "train": ("both_train.csv", 16328006, "f047dba091ad4a1553998a5e428d6012195296a6c1560d4411872f4027b605b2", 13727),
    "val": ("both_val.csv", 1756246, "3caf0abe998f8695dedce27ee7bcd0d49ec914590fee22c8044e56815d89d678", 1488),
    "test": ("both_test.csv", 1803070, "492686b8e0a425533eb4e097234bdd47035ebe252ed43bfc89566a14041eee8c", 1488),
}
LABEL_IDS = {"adhd":"0","anxiety":"1","bipolar":"2","depression":"3","ptsd":"4","none":"5"}
TARGET = {"anxiety":0, "depression":1}
SCHEMA = ("ID","title","post","class_name","class_id")
SEEDS = (42,123,456)


@dataclass(frozen=True, repr=False)
class PrivateRow:
    key: str
    title: str
    body: str
    label: int
    split: str


def _verify_payload(payload, pin):
    if len(payload) != pin[1] or hashlib.sha256(payload).hexdigest() != pin[2]:
        raise ContractError("Pinned source size/hash mismatch; stop and re-audit")


def _verified_inputs(data_dir):
    """Return already-verified train and val bytes; stream test hash only."""
    p = Path(data_dir)
    payloads = {}
    for split in ("train","val"):
        pin = PINS[split]
        payload = (p / pin[0]).read_bytes()
        _verify_payload(payload,pin)
        payloads[split] = payload
    test_pin = PINS["test"]
    h = hashlib.sha256()
    count = 0
    with (p / test_pin[0]).open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            count += len(block)
            h.update(block)
    if count != test_pin[1] or h.hexdigest() != test_pin[2]:
        raise ContractError("Held-out source hash mismatch; stop without evaluation")
    return payloads


def _parse_train_validation(payloads):
    rows, seen = [], set()
    if set(payloads)!={"train","val"}:
        raise ContractError("Only train and validation records may be parsed")
    for split in ("train","val"):
        reader = csv.DictReader(io.StringIO(payloads[split].decode("utf-8-sig"),newline=""),strict=True)
        if tuple(reader.fieldnames or ())!=SCHEMA:
            raise ContractError("Unexpected pinned CSV schema")
        n=0
        for row in reader:
            n+=1
            if None in row or any(not isinstance(row[k],str) or not row[k].strip() for k in SCHEMA):
                raise ContractError("Missing or malformed source fields")
            key=row["ID"]
            if key in seen or LABEL_IDS.get(row["class_name"])!=row["class_id"]:
                raise ContractError("Duplicate ID or source mapping mismatch")
            seen.add(key)
            if row["class_name"] in TARGET:
                rows.append(PrivateRow(key,row["title"],row["post"],TARGET[row["class_name"]],split))
        if n != PINS[split][3]:
            raise ContractError("Unexpected pinned source row count")
    before={s:dict(Counter(r.label for r in rows if r.split==s)) for s in ("train","val")}
    if before!={"train":{0:2422,1:2450},"val":{0:248,1:248}}:
        raise ContractError("Unexpected audited binary counts")
    return rows


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def _shingles(text):
    words=re.findall(r"\w+",_normalize(text))
    return {tuple(words[i:i+5]) for i in range(len(words)-4)}


def _lexical_quarantine(rows):
    """CP-02 exact prefix-filtered shingle Jaccard >= 4/5 connected components."""
    shingles=[_shingles(r.body) for r in rows]
    frequency=Counter()
    for s in shingles:
        frequency.update(s)
    indexed=defaultdict(list)
    graph=defaultdict(set)
    pairs=mixed_pairs=cross_pairs=0
    for i,current in enumerate(shingles):
        if not current:
            continue
        ordered=sorted(current,key=lambda v:(frequency[v],v))
        prefix=ordered[:len(current)-((4*len(current)+4)//5)+1]
        candidates={j for v in prefix for j in indexed[v]}
        for j in candidates:
            prior=shingles[j]
            if 5*min(len(prior),len(current))<4*max(len(prior),len(current)):
                continue
            intersection=len(prior & current)
            if 5*intersection<4*(len(prior)+len(current)-intersection):
                continue
            graph[i].add(j);graph[j].add(i)
            pairs+=1
            mixed_pairs+=int(rows[i].label!=rows[j].label)
            cross_pairs+=int(rows[i].split!=rows[j].split)
        for v in prefix:
            indexed[v].append(i)
    # Exact normalized bodies, including bodies too short for shingles.
    exact=defaultdict(list)
    for i,row in enumerate(rows):
        exact[_normalize(row.body)].append(i)
    for group in exact.values():
        if len(group)>1:
            for i in group[1:]:
                graph[group[0]].add(i);graph[i].add(group[0])
    visited,discard=set(),set()
    mixed_groups=groups=0
    for start in graph:
        if start in visited:
            continue
        component={start};visited.add(start);todo=[start]
        while todo:
            for j in graph[todo.pop()]-visited:
                visited.add(j);component.add(j);todo.append(j)
        groups+=1
        if len({rows[i].label for i in component})>1:
            mixed_groups+=1;discard.update(component)
        else:
            # Same-label retain held-out first, then generated ID as tie-breaker.
            keep=min(component,key=lambda i:(0 if rows[i].split=="val" else 1,rows[i].key))
            discard.update(component-{keep})
    removed=Counter((rows[i].split,rows[i].label) for i in discard)
    summary={
        "qualifying_shingle_pairs":pairs,"conflicting_shingle_pairs":mixed_pairs,
        "cross_split_shingle_pairs":cross_pairs,"connected_groups":groups,
        "mixed_groups":mixed_groups,"rows_removed":len(discard),
        "removals_by_split_and_label":{s:{str(k):removed[s,k] for k in (0,1)} for s in ("train","val")},
    }
    return [r for i,r in enumerate(rows) if i not in discard],summary


def _prepared(data_dir):
    # Test bytes were streamed for integrity only; CP-02 audit established zero
    # binary cross-split near duplicates in these exact pinned files.
    rows=_parse_train_validation(_verified_inputs(data_dir))
    kept,audit=_lexical_quarantine(rows)
    expected={
        "qualifying_shingle_pairs":7,"conflicting_shingle_pairs":5,"cross_split_shingle_pairs":0,
        "connected_groups":2,"mixed_groups":2,"rows_removed":6,
        "removals_by_split_and_label":{"train":{"0":3,"1":3},"val":{"0":0,"1":0}}
    }
    if audit!=expected:
        raise ContractError("Deduplication result differs from CP-02 frozen audit; stop")
    train=sorted((r for r in kept if r.split=="train"),key=lambda r:r.key)
    val=sorted((r for r in kept if r.split=="val"),key=lambda r:r.key)
    if Counter(r.label for r in train)!={0:2419,1:2447} or Counter(r.label for r in val)!={0:248,1:248}:
        raise ContractError("Prepared split counts differ from preregistration")
    return train,val,audit


def _text(row):
    title,body=clean_text(row.title),clean_text(row.body)
    if not title or not body:
        raise ContractError("A source field became empty after the registered sanitization; stop")
    # Classical models use the whole original unique text, not transformer truncation.
    return title+"\n\n"+body


def _balanced_indices(labels,seed):
    if seed not in SEEDS or set(labels)!={0,1}:
        raise ContractError("Invalid seed or missing training label")
    buckets=[[i for i,y in enumerate(labels) if y==c] for c in (0,1)]
    rng=random.Random(seed)
    count=max(map(len,buckets))
    indices=[]
    for group in buckets:
        indices.extend(group+rng.choices(group,k=count-len(group)))
    rng.shuffle(indices)
    return indices


def run_validation_only(data_dir, *, local_research_acknowledgement):
    if local_research_acknowledgement is not True:
        raise ContractError("Owner-approved local research scope acknowledgement required")
    prep_start=perf_counter()
    train,val,audit=_prepared(data_dir)
    prep_seconds=perf_counter()-prep_start
    y_train=[r.label for r in train];y_val=[r.label for r in val]
    vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=50000,sublinear_tf=True,norm="l2",
                              lowercase=True,token_pattern=r"(?u)\b\w\w+\b")
    with threadpool_limits(limits=4):
        start=perf_counter()
        X_train=vectorizer.fit_transform([_text(r) for r in train])
        X_val=vectorizer.transform([_text(r) for r in val])
        vectorization_seconds=perf_counter()-start
        runs=[]
        for seed in SEEDS:
            idx=_balanced_indices(y_train,seed)
            y=[y_train[i] for i in idx]
            if Counter(y)!={0:2447,1:2447}:
                raise ContractError("Unexpected balanced training supports")
            X=X_train[idx]
            for cond,estimator,kind in (
                ("E1",LogisticRegression(C=1.,penalty="l2",solver="lbfgs",max_iter=2000,random_state=seed),"probability"),
                ("E2",LinearSVC(C=1.,random_state=seed),"margin"),
            ):
                start=perf_counter()
                with warnings.catch_warnings(record=True) as logged:
                    warnings.simplefilter("always",ConvergenceWarning)
                    estimator.fit(X,y)
                fit_seconds=perf_counter()-start
                convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in logged)
                if estimator.classes_.tolist()!=[0,1]:
                    raise ContractError("Unexpected estimator label ordering")
                start=perf_counter()
                pred=estimator.predict(X_val)
                if kind=="probability":
                    probs=estimator.predict_proba(X_val)
                    if probs.shape!=(len(y_val),2) or any(abs(float(row.sum())-1)>1e-8 for row in probs):
                        raise ContractError("Invalid probability output matrix")
                    score=probs[:,1]
                else:
                    score=estimator.decision_function(X_val)
                predict_seconds=perf_counter()-start
                metric=binary_summary(y_val,pred,score,score_kind=kind)
                runs.append({
                    "condition":cond,"seed":seed,"split":"validation",
                    "status":"convergence_warning" if convergence_warning else "completed",
                    "estimator_parameters":estimator.get_params(deep=False),
                    "fit_seconds":fit_seconds,"prediction_seconds":predict_seconds,
                    "training_presentations":len(y),"training_support":{"0":2447,"1":2447},
                    "metrics":metric,
                })
    # All rows, vocab, models, scores and labels remain process-local; no serialization.
    return {
        "checkpoint":"CP-06 CPU baseline validation","dataset":"Dataset A (alternative benchmark)",
        "source":"https://github.com/amurark/mental-health-classification",
        "data_use_basis":"owner-directed local noncommercial student research; authors' research invitation; explicit dataset license and third-party rights not verified",
        "source_integrity":{k:{"name":v[0],"size_bytes":v[1],"sha256":v[2],"matched":True} for k,v in PINS.items()},
        "label_order":["anxiety","depression"],"deduplication":audit,
        "source_train_rows":4872,"prepared_train_rows":4866,"validation_rows":496,
        "test_rows_scored":0,"test_csv_parsed":False,
        "prep_seconds":prep_seconds,"shared_vectorization_seconds":vectorization_seconds,
        "vocabulary_size":len(vectorizer.vocabulary_),"vectorizer":{"ngram_range":[1,2],"max_features":50000,
        "sublinear_tf":True,"norm":"l2","lowercase":True,"token_pattern":r"(?u)\b\w\w+\b"},
        "runtime":{"python":sys.version.split()[0],"device":"CPU","thread_limit":4,
        "packages":{n:version(n) for n in ("scikit-learn","numpy","scipy","joblib","threadpoolctl")}},
        "runs":runs,"real_fit_count":len(runs),
        "notice":"Validation only; not a final held-out test or clinical diagnosis. Alternative dataset, no author-disjoint guarantee. Aggregate only."
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--acknowledge-local-research-only",action="store_true")
    args=parser.parse_args()
    try:
        report=run_validation_only(args.data_dir,local_research_acknowledgement=args.acknowledge_local_research_only)
    except (ContractError,OSError,UnicodeError,csv.Error) as exc:
        # Avoid traceback/raw text, identifiers or full file paths in output.
        raise SystemExit(str(exc) if isinstance(exc,ContractError) else "Source or validation error; stopped without metrics.")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
