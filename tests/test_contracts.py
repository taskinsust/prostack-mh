import csv
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import unittest

from prostack_mh.config import ContractConfig, ContractError, UnsupportedMode, parse_config, load_config
from prostack_mh.data import (FixtureCSV, Fold, Record, prepare_fixture, make_folds, validate_folds,
                               balance_fit)
from prostack_mh.fixtures import fixture_csv, sample_fixtures
from prostack_mh.preprocessing import TextPair, EncodedPair, SyntheticTokenizer, prepare_pair
from prostack_mh.stacking import (BranchPrediction, OOFRow, ToyMetaCoefficients, assemble_oof,
                                  softmax, stack_features, synthetic_stack, category_index)
from prostack_mh.__main__ import smoke


ROOT = Path(__file__).resolve().parents[1]


def extend(fixtures, split, extra_rows):
    result = []
    for fixture in fixtures:
        if fixture.split != split:
            result.append(fixture)
        else:
            rows = list(csv.reader(io.StringIO(fixture.payload.decode())))[1:]
            result.append(fixture_csv(split, rows + list(extra_rows)))
    return tuple(result)


class ConfigTests(unittest.TestCase):
    def test_config(self):
        config = load_config(ROOT / "cp04-contract-config.json")
        self.assertEqual(config, ContractConfig())

    def test_unsupported_modes(self):
        for mode in ("benchmark_train", "benchmark_evaluate", "explain_audit", "research_demo"):
            with self.subTest(mode=mode), self.assertRaises(UnsupportedMode):
                ContractConfig(mode=mode)
        with self.assertRaises(UnsupportedMode):
            ContractConfig(data_rights_status="approved")

    def test_unknown_config_fields(self):
        data = json.loads((ROOT / "cp04-contract-config.json").read_text())
        data["data_dir"] = "not-supported"
        with self.assertRaises(ContractError):
            parse_config(data)

    def test_mapping_and_limits_frozen(self):
        for changes in ({"label_order": ("depression", "anxiety")}, {"fold_count": 4},
                        {"max_length": 321}, {"schema_version": True}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                ContractConfig(**changes)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.config = ContractConfig()
        self.fixtures = sample_fixtures()

    def test_counts_and_determinism(self):
        data = prepare_fixture(self.config, self.fixtures)
        self.assertEqual(data.counts(), {"train": {"0": 8, "1": 9}, "val": {"0": 2, "1": 2}, "test": {"0": 2, "1": 2}})
        self.assertEqual(data, prepare_fixture(self.config, self.fixtures))

    def test_checksum_failure(self):
        changed = replace(self.fixtures[0], payload=self.fixtures[0].payload + b"x")
        with self.assertRaisesRegex(ContractError, "checksum"):
            prepare_fixture(self.config, (changed, *self.fixtures[1:]))

    def test_wrong_schema(self):
        payload = b"ID,title,post,label\nsynthetic-a,x,y,0\n"
        f = FixtureCSV("train", payload, hashlib.sha256(payload).hexdigest())
        with self.assertRaisesRegex(ContractError, "schema"):
            prepare_fixture(self.config, (f, *self.fixtures[1:]))

    def test_nonfixture_source_rejected(self):
        with self.assertRaises(UnsupportedMode):
            prepare_fixture(self.config, ("some.csv", "some.csv", "some.csv"))
        with self.assertRaises(UnsupportedMode):
            prepare_fixture(self.config, (replace(self.fixtures[0], provenance="unknown"), *self.fixtures[1:]))

    def test_label_class_mapping(self):
        changed = extend(self.fixtures, "train", [("synthetic-extra", "title", "body", "anxiety", "3")])
        with self.assertRaisesRegex(ContractError, "class mapping"):
            prepare_fixture(self.config, changed)

    def test_exclude_non_target(self):
        data = prepare_fixture(self.config, extend(self.fixtures, "train", [("synthetic-other", "unused", "unrelated", "adhd", "0")]))
        self.assertEqual(data.filtered, 1)
        self.assertEqual(len(data.records), 25)

    def test_missing_blank_and_foreign_keys(self):
        for row in (("synthetic-blank", " ", "body", "anxiety", "1"),
                    ("external-id", "title", "body", "anxiety", "1"),
                    ("synthetic-train10", "repeat", "different", "anxiety", "1")):
            with self.subTest(row=row[0]), self.assertRaises(ContractError):
                prepare_fixture(self.config, extend(self.fixtures, "train", [row]))

    def test_same_label_cross_split_keeps_test(self):
        body = "a fictional bronze telescope sits near a colorful wooden cupboard"
        rows = extend(self.fixtures, "train", [("synthetic-a", "one", body, "anxiety", "1")])
        rows = extend(rows, "test", [("synthetic-b", "two", body, "anxiety", "1")])
        data = prepare_fixture(self.config, rows)
        self.assertEqual(data.deduplicated, ("synthetic-a",))
        self.assertIn("synthetic-b", {r.key for r in data.records})

    def test_duplicate_transitive_mixed_group(self):
        words = [f"token{i}" for i in range(20)]
        a, b, c = words[:], words[:], words[:]
        b[0] = c[0] = "otherstart"; c[-1] = "otherend"
        entries = [(f"synthetic-chain-{i}", f"title{i}", " ".join(w), label, sid)
                   for i, (w, label, sid) in enumerate(((a, "anxiety", "1"), (b, "anxiety", "1"), (c, "depression", "3")))]
        data = prepare_fixture(self.config, extend(self.fixtures, "train", entries))
        self.assertEqual(len(data.quarantined), 3)
        self.assertFalse(data.deduplicated)

    def test_exact_short_body_conflict(self):
        rows = [("synthetic-short-a", "Title A", "toy bird", "anxiety", "1"),
                ("synthetic-short-b", "Different title", "TOY  BIRD", "depression", "3")]
        data = prepare_fixture(self.config, extend(self.fixtures, "train", rows))
        self.assertEqual(data.quarantined, ("synthetic-short-a", "synthetic-short-b"))

    def test_overlapping_titles_not_dedup(self):
        rows = [("synthetic-title-a", "Same example", "one two three four five six seven", "anxiety", "1"),
                ("synthetic-title-b", "Same example", "alpha beta gamma delta epsilon zeta eta", "depression", "3")]
        data = prepare_fixture(self.config, extend(self.fixtures, "train", rows))
        self.assertFalse(data.deduplicated or data.quarantined)


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.config = ContractConfig()
        self.data = prepare_fixture(self.config, sample_fixtures())
        self.folds = make_folds(self.config, self.data, 42)

    def test_five_folds_per_seed(self):
        for seed in self.config.seeds:
            folds = make_folds(self.config, self.data, seed)
            self.assertEqual(folds, make_folds(self.config, self.data, seed))
            validate_folds(self.data, folds, 5)
            self.assertEqual(len(set(k for f in folds for k in f.oof_ids)), 17)

    def test_held_out_record_rejected(self):
        held = next(r.key for r in self.data.records if r.split == "test")
        bad = replace(self.folds[0], fit_ids=self.folds[0].fit_ids + (held,))
        with self.assertRaises(ContractError):
            validate_folds(self.data, (bad, *self.folds[1:]), 5)
        with self.assertRaises(ContractError):
            balance_fit(self.data, (held,), 42)

    def test_oof_selection_overlap_rejected(self):
        f = self.folds[0]
        bad = replace(f, selection_ids=f.selection_ids + (f.oof_ids[0],))
        with self.assertRaises(ContractError):
            validate_folds(self.data, (bad, *self.folds[1:]), 5)

    def test_global_duplicate_id_rejected(self):
        r = self.data.records[0]
        bad = replace(self.data, records=self.data.records + (replace(r, split="test"),))
        with self.assertRaises(ContractError):
            make_folds(self.config, bad, 42)

    def test_balance_does_not_expand_outside_fit(self):
        labels = {r.key: r.label for r in self.data.records}
        for f in self.folds:
            result = balance_fit(self.data, f.fit_ids, 42)
            self.assertEqual(set(result), set(f.fit_ids))
            self.assertEqual(sum(labels[k] == 0 for k in result), sum(labels[k] == 1 for k in result))
            self.assertEqual(result, balance_fit(self.data, f.fit_ids, 42))


class PreprocessingTests(unittest.TestCase):
    def test_pair_redacts_patterns_preserves_case(self):
        pair = prepare_pair(TextPair("<b>Case!</b>", "Not sad! &#128578; http://example.test @example u/example x@y.test"))
        self.assertEqual(pair.title, "Case!")
        self.assertIn("Not sad! 🙂", pair.body)
        self.assertIn("[URL]", pair.body)
        self.assertIn("[EMAIL]", pair.body)
        self.assertEqual(pair.body.count("[HANDLE]"), 2)

    def test_pair_limits_and_empty(self):
        for pair in (TextPair(" ", "<b></b>"), TextPair("x" * 1001, "x"), TextPair("x", "x" * 20001)):
            with self.assertRaises(ContractError):
                prepare_pair(pair)

    def test_pair_truncation_deterministic(self):
        tokenizer = SyntheticTokenizer()
        pair = TextPair("one two three", "word " * 500)
        result = tokenizer.encode(pair, ContractConfig())
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.input_ids), 320)
        self.assertIn(0, result.field_ids)
        self.assertIn(1, result.field_ids)
        self.assertEqual(result, tokenizer.encode(pair, ContractConfig()))
        self.assertEqual(result.input_ids[0], 0)

    def test_invalid_encoded_mask(self):
        with self.assertRaises(ContractError):
            EncodedPair((1, 2), (1, 0), (0, 1), False).validate(320)


class StackTests(unittest.TestCase):
    def setUp(self):
        self.config = ContractConfig()
        self.data = prepare_fixture(self.config, sample_fixtures())
        self.folds = make_folds(self.config, self.data, 42)
        self.r = BranchPrediction("roberta", (1.0, 2.0), softmax((1.0, 2.0)))
        self.d = BranchPrediction("distilroberta", (2.0, 1.0), softmax((2.0, 1.0)))
        y = {r.key: r.label for r in self.data.records}
        self.rows = tuple(OOFRow(k, y[k], f.index, p) for f in self.folds for k in f.oof_ids for p in (self.r, self.d))

    def test_softmax_extreme_and_invalid(self):
        self.assertEqual(softmax((1000., -1000.)), (1.0, 0.0))
        for z in ((math.nan, 0), (math.inf, 0), (0,), (True, 1)):
            with self.assertRaises(ContractError):
                softmax(z)

    def test_probability_and_order_fail(self):
        for p in ((0.9, 0.9), (-0.1, 1.1), (0.5, 0.5)):
            with self.assertRaises(ContractError):
                BranchPrediction("roberta", (1., 2.), p)
        with self.assertRaises(ContractError):
            replace(self.r, label_order=("depression", "anxiety"))
        with self.assertRaises(ContractError):
            stack_features(self.d, self.r)

    def test_oof_alignment_independent_of_prediction_order(self):
        matrix = assemble_oof(self.data, self.folds, self.rows, self.config)
        self.assertEqual(len(matrix.keys), 17)
        self.assertEqual(matrix.probabilities[0], self.r.probs + self.d.probs)
        self.assertEqual(matrix.logits[0], (1., 2., 2., 1.))
        self.assertEqual(matrix, assemble_oof(self.data, self.folds, self.rows[::-1], self.config))

    def test_oof_missing_duplicate_wrong_label_fold(self):
        row = self.rows[0]
        for rows in (self.rows[1:], self.rows + (row,), (replace(row, label=1-row.label), *self.rows[1:]),
                     (replace(row, fold=(row.fold + 1) % 5), *self.rows[1:])):
            with self.assertRaises(ContractError):
                assemble_oof(self.data, self.folds, rows, self.config)

    def test_oof_held_out_row(self):
        held = next(r for r in self.data.records if r.split == "test")
        with self.assertRaises(ContractError):
            assemble_oof(self.data, self.folds, self.rows + (OOFRow(held.key, held.label, 0, self.r),), self.config)

    def test_toy_meta_formula_and_tie(self):
        meta = ToyMetaCoefficients((0.1, 0.2, 0.3, -0.4), 0.2)
        s = stack_features(self.r, self.d)
        want = 1 / (1 + math.exp(-(0.2 + sum(x*w for x, w in zip(s, meta.weights)))))
        self.assertAlmostEqual(synthetic_stack(meta, self.r, self.d)[1], want)
        self.assertEqual(category_index((0.5, 0.5)), 0)

    def test_missing_meta_or_real_artifact_rejected(self):
        with self.assertRaises(UnsupportedMode):
            synthetic_stack(None, self.r, self.d)
        with self.assertRaises(UnsupportedMode):
            ToyMetaCoefficients((0, 0, 0, 0), 0, "trained")

    def test_smoke_is_not_accuracy(self):
        result = smoke(self.config)
        self.assertEqual(result["status"], "synthetic_contract_passed")
        self.assertIsNone(result["research_metric"])
        self.assertEqual(result["real_training_runs"], 0)


if __name__ == "__main__":
    unittest.main()
