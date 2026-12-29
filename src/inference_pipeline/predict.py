"""Inference pipeline: load the champion, forecast all 45 segments, store the forecasts (batch, D13).

    uv run python -m src.inference_pipeline.predict             # champion from W&B, features and forecasts on GCS
    uv run python -m src.inference_pipeline.predict --offline   # newest local model, everything under data/

The features come ready-made from the feature store, built by the same code as the training rows.
"""

import argparse
from datetime import UTC, datetime

import pandas as pd

from src.common.config import git_commit
from src.common.feature_store import load_features, load_manifest, newest_rows
from src.common.forecast_store import write_forecasts
from src.common.registry import RegisteredModel, load_champion, load_local
from src.common.storage import get_store
from src.feature_pipeline.config import N_SEGMENTS, RATE_RANGE


def build_forecasts(rows: pd.DataFrame, champion: RegisteredModel, manifest: dict, now: datetime) -> pd.DataFrame:
    """One row per segment. Every row names the model, the features and the code that made it."""
    members = champion.model.member_forecasts(rows)
    return pd.DataFrame(
        {
            "run": now.strftime("%Y-%m-%dT%H%M%SZ"),
            "created_at": now.isoformat(timespec="seconds"),
            "model_version": champion.version,
            "feature_version": manifest["version"],
            "feature_time": rows["as_of"].dt.strftime("%Y-%m-%d"),
            "git_commit": git_commit(),
            "segment": rows["segment"],
            "gender": rows["gender"],
            "nationality": rows["nationality"],
            "age_group": rows["age_group"],
            "target_quarter": rows["target_quarter"],
            "forecast": members.mean(axis=1),
            # Forecast of each member; empty if the champion does not have it (D20)
            "forecast_with_macro": members.get("with_macro", float("nan")),
            "forecast_without_macro": members.get("without_macro", float("nan")),
            # Mean absolute error of this segment in the backtest; empty for models registered in MS3
            "typical_error": rows["segment"].map(champion.card.get("segment_mae", {})).astype(float),
            "latest_quarter": rows["quarter_t"],
            "latest_rate": rows["rate_t"],
            "rate_year_earlier": rows["rate_t3"],
            "low_reliability": rows["status_t"] == "U",  # BFS flag of the latest value (D9)
        }
    ).reset_index(drop=True)


def check_forecasts(forecasts: pd.DataFrame, n_segments: int = N_SEGMENTS) -> None:
    """Stop instead of publishing an incomplete or implausible set of forecasts."""
    low, high = RATE_RANGE
    if len(forecasts) != n_segments or forecasts["segment"].nunique() != n_segments:
        raise ValueError(f"expected one forecast for each of {n_segments} segments, got {len(forecasts)} rows")
    if forecasts["target_quarter"].nunique() != 1:
        raise ValueError(f"forecasts for more than one quarter: {sorted(forecasts['target_quarter'].unique())}")
    bad = forecasts[~forecasts["forecast"].between(low, high)]  # also catches NaN
    if len(bad):
        raise ValueError(f"forecasts outside {RATE_RANGE} %: {bad.set_index('segment')['forecast'].to_dict()}")


def run(offline: bool = False) -> pd.DataFrame:
    store = get_store(offline)
    features, manifest = load_features(store), load_manifest(store)
    champion = load_local() if offline else load_champion()

    forecasts = build_forecasts(newest_rows(features), champion, manifest, datetime.now(UTC))
    check_forecasts(forecasts)
    location = write_forecasts(store, forecasts["run"].iloc[0], forecasts)

    national = forecasts.set_index("segment").loc["National total"]
    print(f"model {champion.version} | features {manifest['version']} | target quarter {national['target_quarter']}")
    print(f"national total: {national['forecast']:.2f} % (latest official: {national['latest_rate']:.2f} %)")
    print(f"stored {len(forecasts)} forecasts in {location}")
    return forecasts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="newest model in data/models/ and local feature store")
    run(offline=parser.parse_args().offline)


if __name__ == "__main__":
    main()
