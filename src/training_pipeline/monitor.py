"""Input drift and nowcast stability monitor (Step 4 / E1).

Compares the latest refresh rows with the same rows in the previous feature version.
Checks WEA and LIK input drift (z-score against training distribution) and nowcast stability.
Writes a small JSON report to data/models/drift_<timestamp>.json. Only logs, no hard failure.

Usage:
    uv run python -m src.training_pipeline.monitor [--offline]
"""

import argparse
import json
from datetime import UTC, datetime

import pandas as pd

from src.common.config import ROOT, load_env
from src.common.feature_store import feature_versions, load_features
from src.common.storage import get_store

DRIFT_COLS = ["wea_13w", "lik_latest"]


def compute_drift(train_rows: pd.DataFrame, refresh_rows: pd.DataFrame) -> dict:
    """Z-score of refresh values against the training distribution."""
    report: dict = {}
    for col in DRIFT_COLS:
        if col not in train_rows.columns or col not in refresh_rows.columns:
            continue
        mu = train_rows[col].mean()
        sigma = train_rows[col].std()
        refresh_mean = refresh_rows[col].mean()
        z = float((refresh_mean - mu) / sigma) if sigma > 0 else 0.0
        report[col] = {"train_mean": float(mu), "train_std": float(sigma), "refresh_mean": float(refresh_mean), "z": z}
        flag = "DRIFT" if abs(z) > 3 else ("WARN" if abs(z) > 2 else "OK")
        report[col]["flag"] = flag
        print(f"  {col}: z={z:+.2f} ({flag})  train μ={mu:.3f} σ={sigma:.3f}  refresh={refresh_mean:.3f}")
    return report


def nowcast_stability(curr_refresh: pd.DataFrame, prev_refresh: pd.DataFrame | None) -> dict:
    """Mean absolute change in rate_t3 (proxy for nowcast stability) between versions."""
    if prev_refresh is None or len(prev_refresh) == 0:
        return {"status": "no_previous_version"}
    common = set(curr_refresh["segment"]) & set(prev_refresh["segment"])
    if not common:
        return {"status": "no_common_segments"}
    curr = curr_refresh[curr_refresh["segment"].isin(common)].set_index("segment")["rate_t3"]
    prev = prev_refresh[prev_refresh["segment"].isin(common)].set_index("segment")["rate_t3"]
    delta = (curr - prev).abs().mean()
    print(f"  nowcast stability: mean |Δrate_t3| = {delta:.4f} pp across {len(common)} segments")
    return {"mean_abs_delta_rate_t3": float(delta), "n_segments": len(common)}


def run(offline: bool = False) -> dict:
    load_env()
    store = get_store(offline)
    versions = feature_versions(store)
    if len(versions) < 1:
        print("No feature versions available, skipping monitor.")
        return {}

    # Load latest and optionally previous version
    curr_features = load_features(store)
    prev_features = load_features(store, versions[-2]) if len(versions) >= 2 else None

    curr_refresh = curr_features[curr_features["kind"] == "refresh"]
    prev_refresh = prev_features[prev_features["kind"] == "refresh"] if prev_features is not None else None

    # Training distribution: all labelled release rows
    train_rows = curr_features[(curr_features["kind"] == "release") & curr_features["y_rate"].notna()]

    print(f"Monitor: version={versions[-1]}, {len(curr_refresh)} refresh rows, {len(train_rows)} training rows")
    print("Input drift (z-score against training distribution):")
    drift_report = compute_drift(train_rows, curr_refresh)
    print("Nowcast stability:")
    stability_report = nowcast_stability(curr_refresh, prev_refresh)

    report = {
        "version": versions[-1],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "drift": drift_report,
        "stability": stability_report,
    }

    # Write report
    models_dir = ROOT / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = models_dir / f"drift_{stamp}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Drift report written to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    run(offline=args.offline)


if __name__ == "__main__":
    main()
