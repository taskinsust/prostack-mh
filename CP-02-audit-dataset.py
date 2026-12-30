"""CP-02 aggregate-only audit of the three author-linked combined CSVs.

Usage: python CP-02-audit-dataset.py --data-dir PATH --output RESULTS.json
Requires Python 3.10+ and the original downloaded files. Does not copy, export,
print, or reproduce individual posts, titles, IDs, or content fingerprints.
"""

import argparse
import collections
import csv
import hashlib
import itertools
import json
import pathlib
import re
import unicodedata

SPLITS = ("train", "val", "test")
SCHEMA = ("ID", "title", "post", "class_name", "class_id")
TARGETS = {"anxiety": 0, "depression": 1}
EXPECTED_SOURCE = {"adhd": "0", "anxiety": "1", "bipolar": "2", "depression": "3", "ptsd": "4", "none": "5"}
PAPER_COUNTS = {"adhd": 3082, "anxiety": 3027, "bipolar": 3009, "depression": 3062, "ptsd": 2501, "none": 2478}


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def groups(rows, key):
    table = collections.defaultdict(list)
    for row in rows:
        value = key(row)
        if value and not (isinstance(value, tuple) and not any(value)):
            table[value].append((row["split"], row["class_name"]))
    repeated = [entries for entries in table.values() if len(entries) > 1]
    intersections = {}
    for a, b in itertools.combinations(SPLITS, 2):
        overlap = [entries for entries in repeated if {a, b} <= {s for s, _ in entries}]
        intersections[f"{a}_{b}"] = len(overlap)
    return {
        "duplicate_groups": len(repeated),
        "rows_in_duplicate_groups": sum(map(len, repeated)),
        "within_split_duplicate_groups": {
            s: sum(sum(x == s for x, _ in entries) > 1 for entries in repeated) for s in SPLITS
        },
        "cross_split_duplicate_groups": sum(len({s for s, _ in entries}) > 1 for entries in repeated),
        "cross_split_group_intersections": intersections,
        "conflicting_label_groups": sum(len({label for _, label in entries}) > 1 for entries in repeated),
    }


def corpus_audit(rows):
    return {
        "rows": len(rows),
        "class_counts": dict(sorted(collections.Counter(r["class_name"] for r in rows).items())),
        "split_class_counts": {split: dict(sorted(collections.Counter(r["class_name"] for r in rows if r["split"] == split).items())) for split in SPLITS},
        "blank_fields": {col: sum(not r[col].strip() for r in rows) for col in ("ID", "title", "post")},
        "both_text_fields_blank": sum(not r["title"].strip() and not r["post"].strip() for r in rows),
        "duplicates": {
            "record_id": groups(rows, lambda r: r["ID"].strip()),
            "exact_title_and_body": groups(rows, lambda r: (r["title"], r["post"])),
            "normalized_title_and_body": groups(rows, lambda r: (normalize(r["title"]), normalize(r["post"]))),
            "normalized_body": groups(rows, lambda r: normalize(r["post"])),
            "normalized_title": groups(rows, lambda r: normalize(r["title"])),
        },
        "target_term_occurrences": {
            label: {
                term: sum(bool(re.search(r"\b" + term + r"\b", r["title"] + " " + r["post"], re.I)) for r in rows if r["class_name"] == label)
                for term in ("anxiety", "depression")
            } for label in TARGETS
        },
    }


def near_duplicate_bodies(rows):
    """Exhaustive 5-word shingle Jaccard >= 0.8 join via prefix filtering.

    Short (<5 word tokens) bodies are excluded. This measures lexical overlap,
    not semantic similarity. Only pair counts, not identifiers, are returned.
    """
    shingle_sets = []
    frequencies = collections.Counter()
    for row in rows:
        words = re.findall(r"\w+", normalize(row["post"]), flags=re.UNICODE)
        shingles = {tuple(words[i:i+5]) for i in range(len(words)-4)}
        shingle_sets.append(shingles)
        frequencies.update(shingles)
    index = collections.defaultdict(list)
    adjacency = collections.defaultdict(set)
    result = {"metric": "Jaccard, unique normalized five-word body shingles", "threshold": 0.8,
              "excluded_short_bodies": sum(not s for s in shingle_sets), "qualifying_pairs": 0,
              "conflicting_label_pairs": 0, "cross_split_pairs": 0,
              "within_split_pairs": {s: 0 for s in SPLITS},
              "cross_split_pair_counts": {f"{a}_{b}": 0 for a,b in itertools.combinations(SPLITS,2)}}
    for i, current in enumerate(shingle_sets):
        if not current:
            continue
        ordered = sorted(current, key=lambda s: (frequencies[s], s))
        prefix = ordered[:len(current) - ((4 * len(current) + 4) // 5) + 1]
        candidates = {j for shingle in prefix for j in index[shingle]}
        for j in candidates:
            prior = shingle_sets[j]
            if 5 * min(len(prior),len(current)) < 4 * max(len(prior),len(current)):
                continue
            intersect = len(prior & current)
            if 5 * intersect < 4 * (len(prior) + len(current) - intersect):
                continue
            result["qualifying_pairs"] += 1
            adjacency[i].add(j)
            adjacency[j].add(i)
            a,b = rows[j]["split"], rows[i]["split"]
            if rows[j]["class_name"] != rows[i]["class_name"]:
                result["conflicting_label_pairs"] += 1
            if a != b:
                result["cross_split_pairs"] += 1
                split_key = "_".join(sorted((a,b), key=SPLITS.index))
                result["cross_split_pair_counts"][split_key] += 1
            else:
                result["within_split_pairs"][a] += 1
        for shingle in prefix:
            index[shingle].append(i)
    # Connected groups support a conservative, auditable proposed quarantine.
    visited = set()
    components = []
    for start in adjacency:
        if start in visited:
            continue
        component = {start}
        todo = [start]
        visited.add(start)
        while todo:
            node = todo.pop()
            for other in adjacency[node] - visited:
                visited.add(other)
                component.add(other)
                todo.append(other)
        components.append(component)
    removals = {s: collections.Counter() for s in SPLITS}
    mixed = 0
    for component in components:
        labels = {rows[i]["class_name"] for i in component}
        if len(labels) > 1:
            mixed += 1
            discard = component
        else:
            # Preserve held-out splits before training when a same-label group
            # spans splits; tie-break deterministically by generated record ID.
            keep = min(component, key=lambda i: (-SPLITS.index(rows[i]["split"]), rows[i]["ID"]))
            discard = component - {keep}
        for i in discard:
            removals[rows[i]["split"]][rows[i]["class_name"]] += 1
    result["connected_duplicate_groups"] = len(components)
    result["rows_in_groups"] = len(visited)
    result["mixed_label_groups"] = mixed
    result["projected_removals_by_split_and_class"] = {s: dict(sorted(removals[s].items())) for s in SPLITS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    rows, files = [], {}
    for split in SPLITS:
        path = args.data_dir / f"both_{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != SCHEMA:
                raise ValueError(f"Unexpected schema in {path.name}")
            split_rows = list(reader)
        for row in split_rows:
            if None in row or any(row[col] is None for col in SCHEMA):
                raise ValueError(f"Malformed CSV row in {path.name}")
            if EXPECTED_SOURCE.get(row["class_name"]) != row["class_id"]:
                raise ValueError(f"Unexpected class mapping in {path.name}")
            row["split"] = split
        files[split] = {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": digest(path), "rows": len(split_rows)}
        rows.extend(split_rows)
    all_data = corpus_audit(rows)
    binary_rows = [row for row in rows if row["class_name"] in TARGETS]
    binary = corpus_audit(binary_rows)
    binary["near_duplicate_bodies"] = near_duplicate_bodies(binary_rows)
    result = {
        "audit_version": "CP-02-v1",
        "source": "https://github.com/amurark/mental-health-classification",
        "files": files,
        "schema": list(SCHEMA),
        "source_class_id_mapping": EXPECTED_SOURCE,
        "reconstruction_binary_mapping": TARGETS,
        "paper_reported_class_counts": PAPER_COUNTS,
        "observed_minus_paper": {label: all_data["class_counts"][label] - count for label, count in PAPER_COUNTS.items()},
        "all_classes": all_data,
        "binary_subset": binary,
        "limitations": [
            "Generated record IDs are not author identifiers; author overlap cannot be measured.",
            "Normalization uses Unicode NFKC, casefolding, and whitespace collapse; five-word shingle overlap detects lexical near duplicates, not paraphrases or semantic duplicates.",
            "Class labels identify source forum categories, not confirmed diagnoses.",
            "No individual records or record-level hashes are exported.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": all_data["rows"], "binary_rows": binary["rows"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
