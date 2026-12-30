"""Bounded, in-memory synthetic dataset validation and fold contracts.

No path-based corpus loader, downloader, training adapter or real-data route.
The fixture marker is a contract, not a security boundary or proof of provenance.
"""
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import itertools
import random
import re
import unicodedata

from .config import ContractConfig, ContractError, UnsupportedMode

SPLITS = ("train", "val", "test")
SCHEMA = ("ID", "title", "post", "class_name", "class_id")
SOURCE_LABELS = {"adhd": "0", "anxiety": "1", "bipolar": "2", "depression": "3", "ptsd": "4", "none": "5"}
TARGET = {"anxiety": 0, "depression": 1}
MAX_FIXTURE_ROWS = 256


@dataclass(frozen=True)
class FixtureCSV:
    split: str
    payload: bytes
    expected_sha256: str
    provenance: str = "independently-authored-synthetic-fixture"


@dataclass(frozen=True)
class Record:
    key: str
    title: str
    body: str
    label: int
    split: str


@dataclass(frozen=True)
class PreparedFixture:
    records: tuple[Record, ...]
    quarantined: tuple[str, ...]
    deduplicated: tuple[str, ...]
    filtered: int
    source_sha256: tuple[tuple[str, str], ...]

    def counts(self):
        return {s: {str(y): sum(r.split == s and r.label == y for r in self.records)
                    for y in (0, 1)} for s in SPLITS}


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _shingles(text):
    words = re.findall(r"\w+", _normalize(text))
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def prepare_fixture(config: ContractConfig, fixtures: tuple[FixtureCSV, ...]) -> PreparedFixture:
    if type(config) is not ContractConfig or config.mode != "synthetic_contract":
        raise UnsupportedMode("Synthetic contract only")
    if type(fixtures) is not tuple or len(fixtures) != 3 or any(type(f) is not FixtureCSV for f in fixtures):
        raise UnsupportedMode("Exactly three in-memory synthetic fixtures are required; paths are not accepted")
    if {f.split for f in fixtures} != set(SPLITS):
        raise ContractError("One fixture required per partition")
    records, seen, digests = [], set(), []
    filtered, total = 0, 0
    for fixture in sorted(fixtures, key=lambda f: SPLITS.index(f.split)):
        if fixture.provenance != "independently-authored-synthetic-fixture" or type(fixture.payload) is not bytes:
            raise UnsupportedMode("Only explicitly synthetic byte fixtures are supported")
        if len(fixture.payload) > 512_000:
            raise ContractError("Synthetic fixture exceeds byte limit")
        digest = hashlib.sha256(fixture.payload).hexdigest()
        if digest != fixture.expected_sha256:
            raise ContractError("Fixture checksum mismatch")
        digests.append((fixture.split, digest))
        try:
            reader = csv.DictReader(io.StringIO(fixture.payload.decode("utf-8-sig"), newline=""), strict=True)
            if tuple(reader.fieldnames or ()) != SCHEMA:
                raise ContractError("Invalid synthetic CSV schema")
            for row in reader:
                total += 1
                if total > MAX_FIXTURE_ROWS:
                    raise ContractError("Synthetic fixture row limit exceeded")
                if None in row or any(not isinstance(row[c], str) or not row[c].strip() for c in SCHEMA):
                    raise ContractError("Missing or malformed synthetic row")
                key = row["ID"]
                if not key.startswith("synthetic-") or key in seen:
                    raise ContractError("Invalid or repeated synthetic record key")
                seen.add(key)
                if SOURCE_LABELS.get(row["class_name"]) != row["class_id"]:
                    raise ContractError("Invalid source class mapping")
                if row["class_name"] not in TARGET:
                    filtered += 1
                    continue
                records.append(Record(key, row["title"], row["post"], TARGET[row["class_name"]], fixture.split))
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ContractError("Invalid synthetic CSV encoding or format") from exc

    # Bounded exact pairwise reference join (not intended for the real corpus).
    parent = list(range(len(records)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    bodies = [_normalize(r.body) for r in records]
    shingles = [_shingles(r.body) for r in records]
    for i, j in itertools.combinations(range(len(records)), 2):
        a, b = shingles[i], shingles[j]
        similar = bodies[i] == bodies[j] or (a and b and 5 * len(a & b) >= 4 * len(a | b))
        if similar:
            parent[root(i)] = root(j)
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(root(i), []).append(r)
    kept, quarantined, deduped = [], [], []
    for group in groups.values():
        if len({r.label for r in group}) > 1:
            quarantined.extend(r.key for r in group)
        else:
            keep = min(group, key=lambda r: (-SPLITS.index(r.split), r.key))
            kept.append(keep)
            deduped.extend(r.key for r in group if r.key != keep.key)
    kept.sort(key=lambda r: (SPLITS.index(r.split), r.key))
    if any({r.label for r in kept if r.split == s} != {0, 1} for s in SPLITS):
        raise ContractError("Each cleaned synthetic partition must retain both classes")
    return PreparedFixture(tuple(kept), tuple(sorted(quarantined)), tuple(sorted(deduped)), filtered, tuple(digests))


@dataclass(frozen=True)
class Fold:
    index: int
    fit_ids: tuple[str, ...]
    selection_ids: tuple[str, ...]
    oof_ids: tuple[str, ...]


def _train_labels(prepared):
    if type(prepared) is not PreparedFixture:
        raise ContractError("Expected a prepared synthetic fixture")
    keys = set()
    for r in prepared.records:
        if (type(r) is not Record or not isinstance(r.key, str) or not r.key.startswith("synthetic-") or
                r.key in keys or r.split not in SPLITS or type(r.label) is not int or r.label not in (0, 1)):
            raise ContractError("Invalid synthetic record, label, split or globally repeated key")
        keys.add(r.key)
    return {r.key: r.label for r in prepared.records if r.split == "train"}


def make_folds(config: ContractConfig, prepared: PreparedFixture, seed: int) -> tuple[Fold, ...]:
    """Deterministic stratified synthetic reference; not production sklearn CV."""
    if type(config) is not ContractConfig or type(seed) is not int or seed not in config.seeds:
        raise ContractError("Unexpected synthetic fixture or seed")
    labels = _train_labels(prepared)
    train = [r for r in prepared.records if r.split == "train"]
    buckets = [[] for _ in range(config.fold_count)]
    for label in (0, 1):
        keys = sorted(r.key for r in train if r.label == label)
        if len(keys) < config.fold_count:
            raise ContractError("Each synthetic training class requires at least five rows")
        random.Random(seed * 100 + label).shuffle(keys)
        for i, key in enumerate(keys):
            buckets[i % config.fold_count].append(key)
    folds = []
    for i, oof in enumerate(buckets):
        remaining = set(labels) - set(oof)
        selected = []
        for label in (0, 1):
            options = sorted(k for k in remaining if labels[k] == label)
            random.Random(seed * 1000 + 10 * i + label).shuffle(options)
            n = max(1, round(len(options) * 0.15))
            if n >= len(options):
                raise ContractError("Insufficient rows for inner fitting")
            selected.extend(options[:n])
        folds.append(Fold(i, tuple(sorted(remaining - set(selected))), tuple(sorted(selected)), tuple(sorted(oof))))
    validate_folds(prepared, tuple(folds), config.fold_count)
    return tuple(folds)


def validate_folds(prepared: PreparedFixture, folds: tuple[Fold, ...], count: int):
    ids = set(_train_labels(prepared))
    if len(folds) != count or {f.index for f in folds} != set(range(count)):
        raise ContractError("Fold IDs/count mismatch")
    covered = Counter()
    for fold in folds:
        sets = [set(fold.fit_ids), set(fold.selection_ids), set(fold.oof_ids)]
        if any(not x for x in sets) or any(len(x) != len(seq) for x, seq in zip(sets, (fold.fit_ids, fold.selection_ids, fold.oof_ids))):
            raise ContractError("Empty or duplicate fold assignment")
        if any(a & b for a, b in itertools.combinations(sets, 2)) or set.union(*sets) != ids:
            raise ContractError("Fold leakage or missing/foreign training record")
        covered.update(fold.oof_ids)
    if set(covered) != ids or any(n != 1 for n in covered.values()):
        raise ContractError("OOF coverage must be exactly once")


def balance_fit(prepared: PreparedFixture, fit_ids: tuple[str, ...], seed: int) -> tuple[str, ...]:
    """Seeded minority upsampling only within explicitly supplied fit indices."""
    rows = _train_labels(prepared)
    if not fit_ids or len(set(fit_ids)) != len(fit_ids) or not set(fit_ids) <= rows.keys():
        raise ContractError("Invalid, repeated or held-out fit key")
    buckets = [[k for k in fit_ids if rows[k] == label] for label in (0, 1)]
    if not all(buckets):
        raise ContractError("Both classes required for balancing")
    rng = random.Random(seed)
    target = max(map(len, buckets))
    result = []
    for keys in buckets:
        result.extend(keys + rng.choices(keys, k=target - len(keys)))
    rng.shuffle(result)
    return tuple(result)
