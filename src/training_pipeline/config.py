"""Settings of the training pipeline, read from config/training.toml (E5)."""

import tomllib

from src.common.config import ROOT

CONFIG_PATH = ROOT / "config" / "training.toml"


def load_config() -> dict:
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    allowed = {"average", *config["models"]}
    if config["served_model"] not in allowed:
        raise ValueError(f"served_model must be one of {sorted(allowed)}, got {config['served_model']!r}")
    return config


def make_recipe(config: dict, feature_columns: list[str], served: str | None = None) -> dict:
    """Everything needed to fit a model again: LightGBM parameters and the feature columns of each member.

    "average" has two members, the other choices one. The recipe is stored in the model card, so a later run can
    repeat the backtest of the champion on new data (E2).
    """
    served = served or config["served_model"]
    names = list(config["models"]) if served == "average" else [served]
    members = {
        name: [c for c in feature_columns if not c.startswith(tuple(config["models"][name]["exclude"]))] for name in names
    }
    return {"name": served, "params": {**config["lightgbm"], "random_state": config["seed"]}, "members": members}
