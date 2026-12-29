"""Monitoring after every inference run: input drift, stability of the forecasts, and the real error once it is known.

    uv run python -m src.inference_pipeline.monitor [--offline]

The official rate arrives once a quarter, so between releases only the inputs and the forecasts can be watched (E1).
DRIFT means: the forecasts are less reliable. It does not start a retraining, because without new labels the new model
would be the same (D23). The report is kept in the bucket (E4).
"""

import argparse
import os
from datetime import UTC, datetime

import pandas as pd

from src.common.feature_store import load_features, load_manifest, newest_rows
from src.common.forecast_store import load_forecast_history, write_report
from src.common.storage import get_store

DRIFT_COLS = ["wea_13w", "lik_latest"]
WARN_Z, DRIFT_Z = 2, 3
SEVERITY = ["OK", "WARN", "DRIFT"]


def flag(z: float) -> str:
    return "DRIFT" if abs(z) > DRIFT_Z else ("WARN" if abs(z) > WARN_Z else "OK")


def compute_drift(train_rows: pd.DataFrame, current_rows: pd.DataFrame) -> dict:
    """Distance of today's inputs from the training data, in standard deviations (z-score)."""
    report = {}
    for col in DRIFT_COLS:
        mean, std, current = train_rows[col].mean(), train_rows[col].std(), current_rows[col].mean()
        if pd.isna(current):
            raise ValueError(f"no current value of {col}")
        z = float((current - mean) / std) if std > 0 else 0.0
        report[col] = {"train_mean": float(mean), "train_std": float(std), "current": float(current), "z": z, "flag": flag(z)}
    return report


def forecast_stability(history: pd.DataFrame) -> dict:
    """Mean absolute change of the forecasts since the previous run, for the same target quarter."""
    runs = sorted(history["run"].unique()) if len(history) else []
    if len(runs) < 2:
        return {"status": "no previous run"}
    previous, current = (history[history["run"] == r].set_index("segment") for r in runs[-2:])
    if previous["target_quarter"].iloc[0] != current["target_quarter"].iloc[0]:
        return {"status": "new target quarter"}
    change = (current["forecast"] - previous["forecast"]).abs()
    return {
        "status": "compared",
        "mean_abs_change": float(change.mean()),
        "largest_change": float(change.max()),
        "largest_change_segment": str(change.idxmax()),
        "model_changed": bool(previous["model_version"].iloc[0] != current["model_version"].iloc[0]),
    }


def official_rates(features: pd.DataFrame) -> pd.DataFrame:
    """Published SAKE rates, taken from the feature table: one row per segment and quarter."""
    rows = features[["segment", "quarter_t", "rate_t"]].drop_duplicates(["segment", "quarter_t"])
    return rows.rename(columns={"quarter_t": "quarter", "rate_t": "rate"}).sort_values(["segment", "quarter"])


def realised_error(history: pd.DataFrame, features: pd.DataFrame) -> dict:
    """MAE of the last forecast made for each quarter whose official rate is known by now."""
    if history.empty:
        return {}
    last = history.sort_values("run").drop_duplicates(["segment", "target_quarter"], keep="last")
    known = last.merge(official_rates(features), left_on=["segment", "target_quarter"], right_on=["segment", "quarter"])
    error = (known["forecast"] - known["rate"]).abs()
    return {quarter: float(value) for quarter, value in error.groupby(known["target_quarter"]).mean().items()}


def run(offline: bool = False) -> dict:
    store = get_store(offline)
    features, manifest = load_features(store), load_manifest(store)
    history = load_forecast_history(store)
    train_rows = features[(features["kind"] == "release") & features["y_rate"].notna()]

    drift = compute_drift(train_rows, newest_rows(features))
    status = max((d["flag"] for d in drift.values()), key=SEVERITY.index)
    stability, realised = forecast_stability(history), realised_error(history, features)

    now = datetime.now(UTC)
    report = {
        "created_at": now.isoformat(timespec="seconds"),
        "feature_version": manifest["version"],
        "model_version": history.sort_values("run")["model_version"].iloc[-1] if len(history) else None,
        "status": status,
        "drift": drift,
        "stability": stability,
        "realised_mae": realised,
    }
    summary = {k: report[k] for k in ("created_at", "feature_version", "model_version", "status")}
    summary |= {f"z_{col}": d["z"] for col, d in drift.items()}
    summary |= {"mean_abs_change": stability.get("mean_abs_change", float("nan"))}
    location = write_report(store, now.strftime("%Y-%m-%dT%H%M%SZ"), report, summary)

    print(f"status: {status}")
    for col, d in drift.items():
        print(f"  {col}: {d['current']:.2f}, training mean {d['train_mean']:.2f}, z = {d['z']:+.2f} ({d['flag']})")
    print(f"  forecasts: {stability}")
    print(f"  realised MAE by quarter: {realised or 'no official value yet for a forecast quarter'}")
    print(f"stored {location}")

    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"drift_status={status}\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true")
    run(offline=parser.parse_args().offline)


if __name__ == "__main__":
    main()
