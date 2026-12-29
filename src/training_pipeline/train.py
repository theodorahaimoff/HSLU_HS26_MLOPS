"""Training pipeline: compare the models, backtest, fit the final model, log it to W&B, promote it if it is better.

    uv run python -m src.training_pipeline.train                        # GCS feature store + W&B
    uv run python -m src.training_pipeline.train --offline --no-wandb   # local feature store, nothing leaves the laptop
    uv run python -m src.training_pipeline.train --feature-version V    # a specific feature version

Walk-forward backtest: for every test quarter, the model is trained only on rows from before the first forecast date
of that quarter, so no label released later is used. Settings are in config/training.toml (E5).
"""

import argparse
import json
import os
import pickle
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.common.config import git_commit, load_env
from src.common.feature_store import load_features, load_manifest
from src.common.model import NowcastModel, fit_model, recipe_from_card
from src.common.registry import COLLECTION, LOCAL_MODELS, REGISTRY_PATH, read_champion, wandb_settings
from src.common.storage import get_store
from src.feature_pipeline.features import feature_columns
from src.feature_pipeline.pull_log import mark_trained
from src.training_pipeline.baselines import baseline_table, reliability_groups
from src.training_pipeline.config import load_config, make_recipe
from src.training_pipeline.promotion import Decision, decide

MIN_TRAINING_ROWS = 10
DAYS_BUCKETS = {"0-30": (0, 30), "31-60": (31, 60), "61+": (61, 9999)}


# --- Backtest ---------------------------------------------------------------------------------------


def labelled_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows with a known label. Refresh rows are left out: they exist for the run date only."""
    return features[features["y_rate"].notna() & features["kind"].isin(["release", "month_end"])]


def period(features: pd.DataFrame, n_quarters: int, end: str | None = None) -> list[str]:
    """The last n target quarters with a label, up to `end`."""
    quarters = [q for q in sorted(labelled_rows(features)["target_quarter"].unique()) if end is None or q <= end]
    return quarters[-n_quarters:]


def training_rows(features: pd.DataFrame, quarter: str) -> pd.DataFrame:
    """Labelled rows from before the first forecast date of `quarter`."""
    rows = labelled_rows(features)
    cutoff = rows.loc[rows["target_quarter"] == quarter, "as_of"].min()
    return rows[rows["as_of"] < cutoff]


def backtest(features: pd.DataFrame, recipe: dict, quarters: list[str]) -> pd.DataFrame:
    """Test rows with the forecast of every member (pred_<member>) and of the model (pred_rate)."""
    rows, parts = labelled_rows(features), []
    for quarter in quarters:
        train = training_rows(features, quarter)
        if len(train) < MIN_TRAINING_ROWS:
            continue
        test = rows[rows["target_quarter"] == quarter].copy()
        members = fit_model(train, recipe).member_forecasts(test)
        parts.append(test.join(members.add_prefix("pred_")).assign(pred_rate=members.mean(axis=1)))
    if not parts:
        raise ValueError("no test quarter with enough training data")
    return pd.concat(parts, ignore_index=True)


# --- Metrics ----------------------------------------------------------------------------------------


def days_bucket(days: int) -> str:
    return next(name for name, (low, high) in DAYS_BUCKETS.items() if low <= days <= high)


def evaluate(rows: pd.DataFrame, groups: pd.Series, target_mae: float, forecast: str = "pred_rate") -> dict:
    """MAE in pp: all segments, by reliability group (D9) and by days since the SAKE release (B4)."""
    error = (rows["y_rate"] - rows[forecast]).abs()
    by_group = error.groupby(rows["segment"].map(groups)).mean()
    by_days = error.groupby(rows["days_since_release"].map(days_bucket)).mean()
    all_a = float(by_group.get("all A", float("nan")))
    return {
        "mae_all_segments": float(error.mean()),
        "mae_all_a_segments": all_a,
        **{f"mae_{name.replace(' ', '_')}": float(value) for name, value in by_group.items() if name != "all A"},
        **{f"mae_days_{name}": float(value) for name, value in by_days.items()},
        "target_met": bool(all_a <= target_mae),
    }


def compare_models(features: pd.DataFrame, config: dict, groups: pd.Series) -> pd.DataFrame:
    """B2, B4: every model and both baselines on the last 12 quarters and on the earlier period."""
    n, target = config["backtest"]["quarters"], config["backtest"]["target_mae"]
    recipe = make_recipe(config, feature_columns(features), served="average")  # contains every member
    out = []
    for end in (None, config["backtest"]["earlier_period_end"]):
        quarters = period(features, n, end)
        rows = backtest(features, recipe, quarters)
        forecasts = {name: f"pred_{name}" for name in recipe["members"]} | {
            "average": "pred_rate",
            "seasonal naive": "rate_t3",
            "persistence": "rate_t",
        }
        for name, column in forecasts.items():
            out.append({"period": f"{quarters[0]}-{quarters[-1]}", "model": name} | evaluate(rows, groups, target, column))
    return pd.DataFrame(out)


# --- Training run -----------------------------------------------------------------------------------


def gate(features: pd.DataFrame, candidate_mae: float, naive_mae: float, quarters: list[str], card: dict) -> Decision:
    """Compare with the champion on the same rows (E2, D21).

    The champion's recipe is backtested again on this feature version. Its stored MAE comes from other test quarters,
    and the fitted champion itself has already seen most of the test quarters, so neither would be a fair comparison.
    """
    champion = read_champion()
    if champion is None:
        return decide(candidate_mae, naive_mae, None, card["label_quarters"], [])
    rows = backtest(features, recipe_from_card(champion.card), quarters)
    metrics = evaluate(rows, reliability_groups(labelled_rows(features)), card["config"]["backtest"]["target_mae"])
    card["compared_with"] = {"version": champion.version, "mae_all_a_segments": metrics["mae_all_a_segments"]}
    known = champion.card.get("label_quarters", [])
    return decide(candidate_mae, naive_mae, metrics["mae_all_a_segments"], card["label_quarters"], known)


def save_local(model: NowcastModel, card: dict, folder: Path, stamp: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stamp}" if stamp else ""
    (folder / f"model{suffix}.pkl").write_bytes(pickle.dumps(model))
    (folder / f"model_card{suffix}.json").write_text(json.dumps(card, indent=2, default=str))


def log_to_wandb(model: NowcastModel, card: dict, comparison: pd.DataFrame, rows: pd.DataFrame, decision: Decision) -> str:
    """One W&B run with config, metrics, tables and the model; links the model to the registry."""
    import wandb

    settings = wandb_settings()
    config = card["config"] | {"feature_version": card["feature_version"], "git_commit": card["git_commit"]}
    columns = ["segment", "target_quarter", "as_of", "kind", "days_since_release", "y_rate", "pred_rate", "rate_t3"]
    with wandb.init(entity=settings["entity"], project=settings["project"], job_type="train", config=config) as run:
        run.log(card["backtest_metrics"])
        run.log({"model_comparison": wandb.Table(dataframe=comparison)})
        run.log({"backtest_predictions": wandb.Table(dataframe=rows[columns].astype({"as_of": str}))})

        artifact = wandb.Artifact(COLLECTION, type="model", description="Swiss unemployment nowcast", metadata=card)
        with tempfile.TemporaryDirectory() as folder:
            save_local(model, card, Path(folder))
            artifact.add_dir(folder)
            run.log_artifact(artifact)
            artifact.wait()
        run.link_artifact(artifact, REGISTRY_PATH, aliases=["latest", *(["champion"] if decision.promote else [])])
        run.summary.update({"promoted": decision.promote, "promotion_reason": decision.reason})
        return run.url


def run(offline: bool = False, feature_version: str | None = None, no_wandb: bool = False) -> dict:
    load_env()
    use_wandb = not (offline or no_wandb)
    if use_wandb and not os.getenv("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is not set. Use --no-wandb to train without logging.")
    config = load_config()
    store = get_store(offline)

    # 1 · Features
    features = load_features(store, feature_version)
    manifest = load_manifest(store, feature_version)
    labelled = labelled_rows(features)
    groups = reliability_groups(labelled)
    print(f"feature version {manifest['version']} (git {manifest.get('git_commit')}), {len(features):,} rows")

    # 2 · Compare the models on both periods (B2, B4)
    comparison = compare_models(features, config, groups)
    print("\nMAE in percentage points:")
    print(comparison.drop(columns="target_met").round(3).to_string(index=False))

    # 3 · Backtest of the served model
    recipe = make_recipe(config, feature_columns(features))
    quarters = period(features, config["backtest"]["quarters"])
    rows = backtest(features, recipe, quarters)
    metrics = evaluate(rows, groups, config["backtest"]["target_mae"])
    naive = evaluate(rows, groups, config["backtest"]["target_mae"], "rate_t3")
    print(f"\nserved model: {recipe['name']}, MAE {metrics['mae_all_a_segments']:.3f} on the reliable segments")
    print(f"target {config['backtest']['target_mae']} (D10): {'met' if metrics['target_met'] else 'not met'}")

    # 4 · Final model on all labelled rows
    model = fit_model(labelled, recipe)
    card = {
        "feature_version": manifest["version"],
        "run_date": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": config,
        "recipe": recipe,
        "training_rows": len(labelled),
        "label_quarters": sorted(labelled["target_quarter"].unique().tolist()),
        "test_quarters": quarters,
        "backtest_metrics": metrics,
        "segment_mae": (rows["y_rate"] - rows["pred_rate"]).abs().groupby(rows["segment"]).mean().round(4).to_dict(),
        "baselines": baseline_table(rows, groups)[["MAE seasonal naive", "MAE persistence"]].to_dict("index"),
    }

    # 5 · Save, log, promote
    save_local(model, card, LOCAL_MODELS, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    if use_wandb:
        decision = gate(features, metrics["mae_all_a_segments"], naive["mae_all_a_segments"], quarters, card)
        url = log_to_wandb(model, card, comparison, rows, decision)
        mark_trained(store, manifest)  # from now on this SAKE release counts as trained (D22)
        print(f"\nW&B run: {url}\npromoted: {decision.promote}, {decision.reason}")
        card |= {"promoted": decision.promote, "promotion_reason": decision.reason}
    else:
        print("\nmodel saved in data/models/, not logged to W&B")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="local feature store, no W&B")
    parser.add_argument("--feature-version", default=None, help="feature version to train on (default: latest)")
    parser.add_argument("--no-wandb", action="store_true", help="skip W&B and the registry")
    args = parser.parse_args()
    run(offline=args.offline, feature_version=args.feature_version, no_wandb=args.no_wandb)


if __name__ == "__main__":
    main()
