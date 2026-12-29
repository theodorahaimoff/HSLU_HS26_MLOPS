"""Versioned Parquet feature store (the course FAQ's "poor man's feature store").

Layout, in the bucket or under data/:

    feature_store/features/version=<timestamp>/features.parquet
    feature_store/features/version=<timestamp>/manifest.json

Version names are UTC run timestamps, e.g. ``2026-12-02T171530Z``, so a second run on the same day
keeps the first (A1). Old date-only versions (``2026-10-15``) still load and sort correctly because
ISO date strings sort before ISO datetime strings of the same day.

``feature_versions()`` only lists versions that have a manifest.json (A1: a partial write without a
manifest is never visible to readers). ``features.parquet`` is always written first.
"""

import io
import json

import pandas as pd

from src.common.storage import Store

FEATURES_PREFIX = "feature_store/features"
LABEL_COLUMNS = ["y_rate", "y_yoy"]


def write_version(store: Store, version: str, features: pd.DataFrame, manifest: dict) -> str:
    """Write features.parquet first, manifest.json last (A1: a partial write has no manifest)."""
    folder = f"{FEATURES_PREFIX}/version={version}"
    buffer = io.BytesIO()
    features.to_parquet(buffer, index=False)
    store.write(f"{folder}/features.parquet", buffer.getvalue())
    # Write manifest last: a reader only sees this version once the manifest exists (A1)
    store.write(f"{folder}/manifest.json", json.dumps(manifest, indent=2, default=str).encode())
    return store.uri(folder)


def feature_versions(store: Store) -> list[str]:
    """All complete versions (have a manifest.json), oldest first.

    Supports both old date-only names (``2026-10-15``) and new timestamp names
    (``2026-12-02T171530Z``); both sort correctly as strings.
    """
    keys = store.list(FEATURES_PREFIX)
    # A1: only versions that have a manifest are visible to readers
    return sorted({k.split("version=", 1)[1].split("/", 1)[0] for k in keys if k.endswith("manifest.json")})


def load_features(store: Store, version: str | None = None) -> pd.DataFrame:
    """Read one feature version, the latest by default."""
    versions = feature_versions(store)
    if not versions:
        raise FileNotFoundError(f"no feature versions under {store.uri(FEATURES_PREFIX)}")
    version = version or versions[-1]
    return pd.read_parquet(io.BytesIO(store.read(f"{FEATURES_PREFIX}/version={version}/features.parquet")))


def load_manifest(store: Store, version: str | None = None) -> dict:
    version = version or feature_versions(store)[-1]
    return json.loads(store.read(f"{FEATURES_PREFIX}/version={version}/manifest.json"))


def newest_rows(features: pd.DataFrame) -> pd.DataFrame:
    """The rows to forecast: one per segment, as of the run date.

    Usually these are the refresh rows. On the day of a SAKE release there are none, and the release rows of that day
    take their place.
    """
    return features[features["as_of"] == features["as_of"].max()]
