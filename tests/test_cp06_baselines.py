"""Independent synthetic-only classical baseline and metric contract tests."""
import unittest

from prostack_mh.config import ContractError
from prostack_mh.cp06_baselines import _design_matrices, run_synthetic_baselines
from prostack_mh.cp06_metrics import binary_summary


class BinaryMetricsTests(unittest.TestCase):
    def test_hand_counted_confusion_and_f1(self):
        # True 0: both correct; true 1: one correct, one missed.
        m = binary_summary([0,0,1,1],[0,0,0,1],[.1,.2,.3,.9], score_kind="probability")
        self.assertEqual(m["confusion_matrix_true_rows_predicted_columns"], [[2,0],[1,1]])
        self.assertAlmostEqual(m["accuracy"], .75)
        self.assertAlmostEqual(m["macro_precision"], 5/6)
        self.assertAlmostEqual(m["macro_recall"], .75)
        self.assertAlmostEqual(m["macro_f1"], (0.8+2/3)/2)
        self.assertAlmostEqual(m["macro_roc_auc"], 1.0)
        self.assertAlmostEqual(m["macro_average_precision"], 1.0)
        self.assertAlmostEqual(m["per_class"]["depression"]["specificity"], 1.0)
        self.assertAlmostEqual(m["brier_depression_probability"], (.01+.04+.49+.01)/4)

    def test_signed_margins_no_probability(self):
        m = binary_summary([0,1,0,1],[0,1,0,1],[-2.,3.,-1.,2.],score_kind="margin")
        self.assertEqual(m["macro_roc_auc"],1)
        self.assertEqual(m["macro_average_precision"],1)
        self.assertIsNone(m["brier_depression_probability"])

    def test_rank_scores_are_not_hard_labels(self):
        m = binary_summary([0,0,1,1],[0,0,0,0],[.1,.2,.3,.4],score_kind="probability")
        self.assertEqual(m["accuracy"],.5)
        self.assertEqual(m["macro_roc_auc"],1)

    def test_reject_wrong_labels_and_absent_class(self):
        for y,p in [([0,0],[0,1]),([0,2],[0,1]),([False,1],[0,1]),([0,1],[0,2])]:
            with self.subTest(y=y,p=p),self.assertRaises(ContractError):
                binary_summary(y,p,[.2,.7],score_kind="probability")

    def test_reject_bad_scores_and_alignment(self):
        for score in ([.1],[-.1,.9],[.2,float("nan")],[.2,float("inf")],[".1",.9]):
            with self.subTest(score=score),self.assertRaises(ContractError):
                binary_summary([0,1],[0,1],score,score_kind="probability")
        with self.assertRaises(ContractError):
            binary_summary([0,1],[0,1],[.1,.9],score_kind="unknown")


class BaselineTests(unittest.TestCase):
    def test_vocabulary_fit_only_and_balanced(self):
        vec, xf, yf, xv, yv, evidence = _design_matrices(42)
        self.assertEqual(evidence["unique_train_rows"],17)
        self.assertEqual(xf.shape[0],18)
        self.assertEqual(yf.count(0),9)
        self.assertEqual(yf.count(1),9)
        self.assertEqual(xv.shape[0],4)
        self.assertEqual(yv.count(0),2)
        self.assertEqual(yv.count(1),2)
        self.assertEqual(evidence["test_rows_scored"],0)
        self.assertTrue(any("trainfixture" in t for t in vec.vocabulary_))
        self.assertFalse(any("valfixture" in t or "testfixture" in t for t in vec.vocabulary_))
        self.assertEqual(vec.ngram_range,(1,2))
        self.assertEqual(vec.max_features,50000)
        self.assertTrue(vec.sublinear_tf)

    def test_seed_gate(self):
        for seed in (0, True, 42.0):
            with self.subTest(seed=seed),self.assertRaises(ContractError):
                _design_matrices(seed)

    def test_run_reports_synthetic_only(self):
        data=run_synthetic_baselines()
        self.assertEqual(data["real_training_runs"],0)
        self.assertIsNone(data["research_metrics"])
        self.assertFalse(data["real_dataset_accessed"])
        self.assertFalse(data["test_scored"])
        self.assertEqual(data["synthetic_fit_count"],6)
        self.assertEqual({(r["condition"],r["seed"]) for r in data["runs"]},
                         {(m,s) for m in ("E1","E2") for s in (42,123,456)})
        for res in data["runs"]:
            self.assertEqual(res["split"],"fictional_validation_only")
            self.assertEqual(res["synthetic_diagnostics"]["n"],4)
            self.assertEqual(res["synthetic_diagnostics"]["score_kind"],
                             "probability" if res["condition"]=="E1" else "margin")
            if res["condition"]=="E2":
                self.assertIsNone(res["synthetic_diagnostics"]["brier_depression_probability"])


if __name__=="__main__":
    unittest.main()
