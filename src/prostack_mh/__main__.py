"""Run the bounded synthetic contract smoke-check. Never trains a model."""
import argparse
import json
from pathlib import Path

from .config import load_config
from .data import prepare_fixture, make_folds, balance_fit
from .fixtures import sample_fixtures
from .preprocessing import TextPair, SyntheticTokenizer
from .stacking import BranchPrediction, OOFRow, assemble_oof, softmax, ToyMetaCoefficients, synthetic_stack


def smoke(config):
    prepared = prepare_fixture(config, sample_fixtures())
    folds = make_folds(config, prepared, config.seeds[0])
    y = {r.key: r.label for r in prepared.records if r.split == "train"}
    # Deliberately fixed, hand-authored inputs: no learned weights or performance.
    r = BranchPrediction("roberta", (0.1, 0.2), softmax((0.1, 0.2)))
    d = BranchPrediction("distilroberta", (0.3, 0.1), softmax((0.3, 0.1)))
    rows = tuple(OOFRow(key, y[key], f.index, branch) for f in folds for key in f.oof_ids for branch in (r, d))
    matrix = assemble_oof(prepared, folds, rows, config)
    encoded = SyntheticTokenizer().encode(TextPair("A toy lantern", "The fictional parcel is violet."), config)
    synthetic_stack(ToyMetaCoefficients((0.1, 0.2, -0.3, 0.4), 0.0), r, d)
    for f in folds:
        balance_fit(prepared, f.fit_ids, config.seeds[0] * 100 + f.index)
    return {"mode": config.mode, "status": "synthetic_contract_passed", "fixture_counts": prepared.counts(),
            "oof_rows": len(matrix.keys), "oof_columns": 4, "synthetic_token_count": len(encoded.input_ids),
            "real_training_runs": 0, "research_metric": None,
            "notice": "Toy contract check only; no trained models, benchmark accuracy or diagnosis."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("cp04-contract-config.json"))
    args = parser.parse_args()
    print(json.dumps(smoke(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
