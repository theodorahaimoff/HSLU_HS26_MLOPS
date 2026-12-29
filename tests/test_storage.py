"""Local store, feature versions and the pull log (D5). GCSStore has the same interface."""

import pandas as pd
import pytest

from src.common.feature_store import feature_versions, load_features, load_manifest, write_version
from src.common.storage import LocalStore
from src.feature_pipeline.pull_log import (
    is_new_sake_release,
    load_pull_log,
    mark_trained,
    needs_training,
    record_pulls,
)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


def pulls(sake: bytes = b"sake-v1", wea: bytes = b"wea-v1") -> dict:
    meta = {"url": "x", "resource_id": None, "published": None, "latest_period": "x"}
    return {"sake": (sake, {"source": "sake"} | meta), "wea": (wea, {"source": "wea"} | meta)}


def test_local_store_round_trip(store):
    store.write("raw/sake/2026-10-25.csv", b"abc")
    assert store.exists("raw/sake/2026-10-25.csv")
    assert store.read("raw/sake/2026-10-25.csv") == b"abc"
    assert store.list("raw") == ["raw/sake/2026-10-25.csv"]
    assert store.list("nothing") == []


def test_feature_versions_and_latest(store):
    for version, value in [("2026-10-25", 1.0), ("2026-11-02", 2.0)]:
        write_version(store, version, pd.DataFrame({"x": [value]}), {"version": version})
    assert feature_versions(store) == ["2026-10-25", "2026-11-02"]
    assert load_features(store)["x"].iloc[0] == 2.0
    assert load_features(store, "2026-10-25")["x"].iloc[0] == 1.0
    assert load_manifest(store)["version"] == "2026-11-02"


def test_load_features_without_versions_fails_clearly(store):
    with pytest.raises(FileNotFoundError):
        load_features(store)


def test_pull_log_stores_only_changed_files(store):
    _, first = record_pulls(store, pulls(), "2026-10-25")
    assert (first["is_new"] == "True").all() and is_new_sake_release(first)

    _, second = record_pulls(store, pulls(wea=b"wea-v2"), "2026-11-02")  # only WEA changed
    assert second.set_index("source")["is_new"].to_dict() == {"sake": "False", "wea": "True"}
    assert not is_new_sake_release(second)
    assert second.set_index("source").loc["sake", "file"] == "raw/sake/2026-10-25.csv"  # points to the old copy
    assert store.list("raw/sake") == ["raw/sake/2026-10-25.csv"]
    assert len(load_pull_log(store)) == 4


def test_rerun_on_the_same_day_replaces_that_days_entries(store):
    record_pulls(store, pulls(), "2026-10-25")
    _, rerun = record_pulls(store, pulls(), "2026-10-25")
    assert (rerun["is_new"] == "True").all()  # still new compared with earlier days
    assert len(load_pull_log(store)) == 2


def test_two_versions_same_day_are_both_kept(store):
    """A1: two runs on the same day use different timestamps and both versions are kept."""
    write_version(store, "2026-12-02T090000Z", pd.DataFrame({"x": [1.0]}), {"v": "first"})
    write_version(store, "2026-12-02T150000Z", pd.DataFrame({"x": [2.0]}), {"v": "second"})
    versions = feature_versions(store)
    assert "2026-12-02T090000Z" in versions
    assert "2026-12-02T150000Z" in versions
    # Latest is the second (lexicographic order: T15 > T09)
    assert load_features(store)["x"].iloc[0] == 2.0
    assert load_features(store, "2026-12-02T090000Z")["x"].iloc[0] == 1.0


def test_version_without_manifest_is_not_listed(store):
    """A1: a partial write (parquet only, no manifest) is invisible to feature_versions."""
    import io as _io
    # Write only the parquet, not the manifest
    buf = _io.BytesIO()
    pd.DataFrame({"x": [42.0]}).to_parquet(buf, index=False)
    store.write("feature_store/features/version=2026-12-01T120000Z/features.parquet", buf.getvalue())
    # Should not appear
    assert feature_versions(store) == []
    # After writing the manifest it appears
    write_version(store, "2026-12-01T120000Z", pd.DataFrame({"x": [42.0]}), {"v": "complete"})
    assert "2026-12-01T120000Z" in feature_versions(store)


def test_retraining_stays_due_until_a_model_was_trained(store):
    """D22: the trigger survives a failed validation or training job on the day of the release."""
    def manifest(content: bytes) -> dict:
        _, this_run = record_pulls(store, pulls(sake=content), "probe")
        return {"version": "v", "sources": this_run.set_index("source")[["sha256"]].to_dict("index")}

    mark_trained(store, manifest(b"sake-v1"))
    _, day1 = record_pulls(store, pulls(sake=b"sake-v2"), "2027-02-18")
    assert needs_training(store, day1)
    _, day2 = record_pulls(store, pulls(sake=b"sake-v2"), "2027-02-19")  # nothing was trained on day 1
    assert not is_new_sake_release(day2) and needs_training(store, day2)
    mark_trained(store, manifest(b"sake-v2"))
    _, day3 = record_pulls(store, pulls(sake=b"sake-v2"), "2027-02-20")
    assert not needs_training(store, day3)
