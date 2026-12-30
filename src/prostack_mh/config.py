"""Fail-closed configuration. CP-04 cannot enable real-data execution."""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping


LABEL_ORDER = ("anxiety", "depression")
BRANCHES = ("roberta", "distilroberta")
EXPECTED_MODELS = {
    "roberta": "FacebookAI/roberta-base",
    "distilroberta": "distilbert/distilroberta-base",
}


class ContractError(ValueError):
    """Invalid or unsupported checkpoint input; never silently substitute."""


class UnsupportedMode(ContractError):
    """Requested operation is outside the approved synthetic checkpoint."""


@dataclass(frozen=True)
class ContractConfig:
    mode: str = "synthetic_contract"
    data_rights_status: str = "unverified"
    label_order: tuple[str, str] = LABEL_ORDER
    seeds: tuple[int, ...] = (42, 123, 456)
    fold_count: int = 5
    max_length: int = 320
    preprocessing_version: str = "cp04-v1"
    schema_version: int = 1

    def __post_init__(self):
        if self.mode != "synthetic_contract" or self.data_rights_status != "unverified":
            raise UnsupportedMode("CP-04 accepts only synthetic_contract with unverified data rights")
        if (any(type(x) is not int for x in (self.schema_version, self.fold_count, self.max_length)) or
                type(self.seeds) is not tuple or any(type(x) is not int for x in self.seeds) or
                self.schema_version != 1 or self.label_order != LABEL_ORDER or
                self.seeds != (42, 123, 456) or self.fold_count != 5 or
                self.max_length != 320 or self.preprocessing_version != "cp04-v1"):
            raise ContractError("Configuration differs from the frozen CP-04 contract")


def parse_config(value: Mapping) -> ContractConfig:
    keys = {"schema_version", "mode", "data_rights_status", "label_order", "seeds",
            "fold_count", "max_length", "preprocessing_version", "model_repositories"}
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ContractError("Unsupported or missing configuration keys")
    if value["model_repositories"] != EXPECTED_MODELS:
        raise ContractError("Model repositories differ from the approved design")
    if type(value["label_order"]) is not list or type(value["seeds"]) is not list:
        raise ContractError("Label order and seeds must be JSON lists")
    if any(type(value[k]) is not int for k in ("schema_version", "fold_count", "max_length")):
        raise ContractError("Integer configuration fields are required")
    if any(type(seed) is not int for seed in value["seeds"]):
        raise ContractError("Integer seeds are required")
    return ContractConfig(
        schema_version=value["schema_version"], mode=value["mode"],
        data_rights_status=value["data_rights_status"], label_order=tuple(value["label_order"]),
        seeds=tuple(value["seeds"]), fold_count=value["fold_count"],
        max_length=value["max_length"], preprocessing_version=value["preprocessing_version"],
    )


def load_config(path: Path) -> ContractConfig:
    """Reads configuration JSON only. No data file loaders are exposed."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError("Cannot read configuration JSON") from exc
    return parse_config(value)
