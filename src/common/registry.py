"""The model registry on W&B: read the champion, and the settings both pipelines share."""

import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.common.config import ROOT, load_env
from src.common.model import NowcastModel

COLLECTION = "unemployment-nowcast"
REGISTRY_PATH = f"wandb-registry-model/{COLLECTION}"
LOCAL_MODELS = ROOT / "data" / "models"


@dataclass
class RegisteredModel:
    version: str  # e.g. "v3", or "local-<time>" in offline mode
    card: dict
    model: NowcastModel | None = None


def wandb_settings() -> dict[str, str]:
    """Entity, project and organisation. Empty variables (as in .env.example) count as not set."""
    load_env()
    return {
        "entity": os.getenv("WANDB_ENTITY") or "theodora-haimoff-hochschule-luzern",
        "project": os.getenv("WANDB_PROJECT") or "hslu-mlops-hs26",
        "org": os.getenv("WANDB_ORG") or "theodora-haimoff-hochschule-luzern-org",
    }


def read_champion() -> RegisteredModel | None:
    """Version and model card of the champion, without the model file. None only if no champion exists yet.

    Every other error (login, network) is raised: treating it as "no champion" would promote any new model (E2).
    """
    artifact = _champion_artifact()
    return RegisteredModel(artifact.version, dict(artifact.metadata or {})) if artifact else None


def load_champion() -> RegisteredModel:
    """Download the champion for inference."""
    artifact = _champion_artifact()
    if artifact is None:
        raise RuntimeError(f"no champion in the registry collection {COLLECTION}")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(artifact.download(root=folder))
        return _read_files(artifact.version, path / "model.pkl", path / "model_card.json")


def load_local(models_dir: Path = LOCAL_MODELS) -> RegisteredModel:
    """Newest model written by `train --offline`."""
    files = sorted(models_dir.glob("model_2*.pkl"))
    if not files:
        raise FileNotFoundError(f"no model in {models_dir}: run `python -m src.training_pipeline.train --offline` first")
    stamp = files[-1].stem.removeprefix("model_")
    return _read_files(f"local-{stamp}", files[-1], models_dir / f"model_card_{stamp}.json")


def _champion_artifact():
    import wandb  # only in the train group (D8)

    settings = wandb_settings()
    # Pin the entity: without it the API uses the account's default team, which may be in another organisation
    api = wandb.Api(overrides={"entity": settings["entity"]})
    try:
        return api.artifact(f"{settings['org']}/{REGISTRY_PATH}:champion")
    except wandb.errors.CommError as exc:
        if "not found" in str(exc).lower() or "does not exist" in str(exc).lower():
            return None
        raise


def _read_files(version: str, model_path: Path, card_path: Path) -> RegisteredModel:
    card = json.loads(card_path.read_text())
    model = pickle.loads(model_path.read_bytes())  # our own artifact; never unpickle a file from elsewhere
    if not isinstance(model, NowcastModel):  # models registered in MS3 are a single regressor
        model = NowcastModel(members={"with_macro": model}, columns={"with_macro": card["feature_columns"]})
    return RegisteredModel(version, card, model)
