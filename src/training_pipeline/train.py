"""Training pipeline: walk-forward backtest, final model, W&B tracking and registry.

CLI:
    uv run python -m src.training_pipeline.train [--offline] [--feature-version V] [--no-wandb]

Walk-forward backtest over the last 12 target quarters. For each test quarter Q:
  - Train on rows whose target quarter was released *before* the first as_of of the rows predicting Q.
  - Test on all rows predicting Q (kind == 'release' or 'month_end').
No label leakage: a release date is strictly before the first observation of the test fold.

Model: one pooled LightGBM regressor on y_yoy. Forecast = rate_t3 + predicted y_yoy (D6).
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ROOT, git_commit, load_env
from src.common.feature_store import load_features, load_manifest
from src.common.storage import get_store
from src.feature_pipeline.features import feature_columns
from src.training_pipeline.baselines import baseline_table, reliability_groups

# Fixed seed for reproducibility
SEED = 42
N_BACKTEST_QUARTERS = 12
# Read from env so CI and local share the same values without hardcoding
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "theodora-haimoff-hochschule-luzern")
WANDB_ORG = os.getenv("WANDB_ORG", "theodora-haimoff-hochschule-luzern-org")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "hslu-mlops-hs26")
WANDB_REGISTRY_COLLECTION = "unemployment-nowcast"

# Small, deterministic LightGBM params
LGBM_PARAMS = {
    "objective": "regression_l1",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "min_child_samples": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": 1,
}

DAYS_SINCE_RELEASE_BUCKETS = [(0, 30), (31, 60), (61, 90), (91, 9999)]


def days_bucket(days: int) -> str:
    for lo, hi in DAYS_SINCE_RELEASE_BUCKETS:
        if lo <= days <= hi:
            return f"{lo}–{min(hi, 999)}+" if hi == 9999 else f"{lo}–{hi}"
    return "unknown"


def prepare_features(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Cast categorical columns and select feature columns."""
    cat_cols = ["gender", "nationality", "age_group", "status_t"]
    out = df[feat_cols].copy()
    for col in cat_cols:
        if col in out.columns:
            out[col] = out[col].astype("category")
    return out


def evaluate(rows: pd.DataFrame, predictions: np.ndarray, groups: pd.Series) -> dict:
    """MAE on the rate by reliability group and by days_since_release bucket."""
    rows = rows.copy()
    rows["pred_y_yoy"] = predictions
    rows["pred_rate"] = rows["rate_t3"] + rows["pred_y_yoy"]
    rows["abs_err"] = (rows["y_rate"] - rows["pred_rate"]).abs()
    rows["group"] = rows["segment"].map(groups)

    result: dict = {}

    # By reliability group (D10)
    for grp, sub in rows.groupby("group"):
        result[f"mae_{grp.replace(' ', '_')}"] = float(sub["abs_err"].mean())
    result["mae_all"] = float(rows["abs_err"].mean())
    result["mae_all_segments"] = result["mae_all"]  # alias used by print_metrics_table

    # D10 target: 28 all-A segments, MAE <= 0.535
    all_a = rows[rows["group"] == "all A"]
    result["mae_all_a_segments"] = float(all_a["abs_err"].mean()) if len(all_a) else float("nan")
    result["d10_target_met"] = bool(result["mae_all_a_segments"] <= 0.535)

    # By days_since_release bucket
    rows["bucket"] = rows["days_since_release"].apply(days_bucket)
    for bucket, sub in rows.groupby("bucket"):
        key = f"mae_days_{bucket.replace('–', '_').replace('+', 'plus')}"
        result[key] = float(sub["abs_err"].mean())

    return result


def walk_forward_backtest(
    features: pd.DataFrame, feat_cols: list[str], groups: pd.Series
) -> tuple[dict, pd.DataFrame]:
    """Walk-forward backtest over the last N_BACKTEST_QUARTERS target quarters.

    Returns (aggregated metrics dict, row-level predictions DataFrame).
    No leakage: each training set includes only rows whose target quarter was released
    *before* the first as_of of the test fold rows predicting that quarter.
    """
    import lightgbm as lgb

    # Only labelled rows (y_rate is not NaN)
    labelled = features[features["y_rate"].notna()].copy()

    # Test on release + month_end rows (not refresh: those may not have a label)
    testable = labelled[labelled["kind"].isin(["release", "month_end"])]

    all_quarters = sorted(testable["target_quarter"].unique())
    test_quarters = all_quarters[-N_BACKTEST_QUARTERS:]

    all_preds: list[pd.DataFrame] = []
    per_quarter_metrics: list[dict] = []

    for q in test_quarters:
        q_rows = testable[testable["target_quarter"] == q]
        # Cutoff = the first as_of of rows predicting Q (the release date of quarter t = Q-1)
        cutoff = q_rows["as_of"].min()
        # Training: labelled rows whose target quarter was released strictly before the cutoff
        # A target quarter is "released" when its as_of appears (the SAKE release row for that target)
        train_rows = labelled[labelled["as_of"] < cutoff]
        if len(train_rows) < 10:
            continue

        X_train = prepare_features(train_rows, feat_cols)
        y_train = train_rows["y_yoy"].values

        X_test = prepare_features(q_rows, feat_cols)

        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        q_df = q_rows.copy()
        q_df["pred_y_yoy"] = preds
        q_df["pred_rate"] = q_df["rate_t3"] + q_df["pred_y_yoy"]
        all_preds.append(q_df)

        q_metrics = evaluate(q_rows, preds, groups)
        q_metrics["target_quarter"] = q
        per_quarter_metrics.append(q_metrics)

    if not all_preds:
        raise ValueError("no test quarters with enough training data")

    all_preds_df = pd.concat(all_preds, ignore_index=True)
    # Aggregate metrics over all test quarters
    agg_metrics = evaluate(
        all_preds_df,
        all_preds_df["pred_y_yoy"].values,
        groups,
    )
    agg_metrics["n_test_quarters"] = len(per_quarter_metrics)
    agg_metrics["test_quarters"] = test_quarters

    return agg_metrics, all_preds_df


def print_metrics_table(metrics: dict, baselines_df: pd.DataFrame) -> None:
    """Print a human-readable comparison of model vs baselines."""
    print("\n--- Backtest results (MAE on rate, pp) ---")
    rows = []
    for grp in ["all A", "some U", "mostly U", "all segments"]:
        key = f"mae_{grp.replace(' ', '_')}"
        model_mae = metrics.get(key, float("nan"))
        sn_key = "MAE seasonal naive"
        pers_key = "MAE persistence"
        if grp in baselines_df.index:
            sn = baselines_df.loc[grp, sn_key]
            pers = baselines_df.loc[grp, pers_key]
        else:
            sn, pers = float("nan"), float("nan")
        rows.append({"group": grp, "model": model_mae, "seasonal_naive": sn, "persistence": pers})
    df = pd.DataFrame(rows).set_index("group")
    df["vs_seasonal_naive_%"] = ((df["model"] / df["seasonal_naive"]) - 1) * 100
    print(df.round(3).to_string())
    print(f"\nD10 target (all A, MAE <= 0.535): {'MET' if metrics.get('d10_target_met') else 'NOT MET'}")
    print(f"All-A MAE: {metrics.get('mae_all_a_segments', float('nan')):.3f} pp")


def save_model(model, model_card: dict, models_dir: Path) -> Path:
    """Save model and model card to data/models/."""
    import pickle

    models_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_path = models_dir / f"model_{stamp}.pkl"
    card_path = models_dir / f"model_card_{stamp}.json"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(card_path, "w") as f:
        json.dump(model_card, f, indent=2, default=str)
    return card_path


def run(offline: bool = False, feature_version: str | None = None, no_wandb: bool = False) -> dict:
    """Full training run: backtest, final model, optional W&B logging."""
    import lightgbm as lgb

    load_env()
    store = get_store(offline)

    # 1 · Load features
    features = load_features(store, feature_version)
    manifest = load_manifest(store, feature_version)
    version = manifest.get("version", feature_version or "unknown")
    print(f"feature version: {version}  created: {manifest.get('created')}  git: {manifest.get('git_commit')}")
    print(f"rows: {len(features):,}  kinds: {features['kind'].value_counts().to_dict()}")

    # 2 · Feature and segment setup
    feat_cols = feature_columns(features)
    labelled = features[features["y_rate"].notna()]
    groups = reliability_groups(labelled)

    # Baseline table (last N_BACKTEST_QUARTERS) for comparison
    testable = labelled[labelled["kind"].isin(["release", "month_end"])]
    all_quarters = sorted(testable["target_quarter"].unique())
    test_quarters = all_quarters[-N_BACKTEST_QUARTERS:]
    test_rows = testable[testable["target_quarter"].isin(test_quarters)]
    baselines_df = baseline_table(test_rows, groups)

    # 3 · Walk-forward backtest
    print("\nRunning walk-forward backtest...")
    backtest_metrics, preds_df = walk_forward_backtest(features, feat_cols, groups)
    print_metrics_table(backtest_metrics, baselines_df)

    # 4 · Final model on all labelled rows
    print("\nFitting final model on all labelled rows...")
    X_all = prepare_features(labelled, feat_cols)
    y_all = labelled["y_yoy"].values
    final_model = lgb.LGBMRegressor(**LGBM_PARAMS)
    final_model.fit(X_all, y_all)

    # 5 · Model card
    label_quarters = sorted(labelled["target_quarter"].unique().tolist())
    model_card = {
        "feature_version": version,
        "run_date": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "params": LGBM_PARAMS,
        "feature_columns": feat_cols,
        "training_rows": int(len(labelled)),
        "label_quarters": label_quarters,
        "backtest_metrics": backtest_metrics,
        "baselines": {
            "seasonal_naive_mae_all_a": float(baselines_df.loc["all A", "MAE seasonal naive"])
            if "all A" in baselines_df.index
            else None,
            "persistence_mae_all_a": float(baselines_df.loc["all A", "MAE persistence"])
            if "all A" in baselines_df.index
            else None,
        },
        "d10_target_met": backtest_metrics.get("d10_target_met"),
    }

    # Save locally
    models_dir = ROOT / "data" / "models"
    card_path = save_model(final_model, model_card, models_dir)
    print(f"\nModel card saved to {card_path}")

    # 6 · W&B logging (skip if --no-wandb or no key)
    wandb_api_key = os.getenv("WANDB_API_KEY")
    use_wandb = not no_wandb and wandb_api_key
    promoted = False
    promotion_reason = "--no-wandb or no key"

    if use_wandb:
        promoted, promotion_reason = _wandb_log(final_model, model_card, backtest_metrics, baselines_df, preds_df, version)
    else:
        print(f"\nSkipping W&B (no_wandb={no_wandb}, key={'set' if wandb_api_key else 'not set'})")

    model_card["promoted"] = promoted
    model_card["promotion_reason"] = promotion_reason
    return model_card


def _wandb_log(
    model, model_card: dict, backtest_metrics: dict, baselines_df: pd.DataFrame, preds_df: pd.DataFrame, version: str
) -> tuple[bool, str]:
    """Log run, model and optionally promote champion to W&B registry."""
    import pickle
    import tempfile

    import wandb

    promoted = False
    promotion_reason = "not promoted"

    with wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, job_type="train", config=model_card["params"] | {"feature_version": version}
    ) as run:
        # Log scalar metrics
        wandb.log(backtest_metrics)

        # Log baseline comparison table
        bl_table = wandb.Table(dataframe=baselines_df.reset_index())
        wandb.log({"baselines": bl_table})

        # Log prediction rows (sample to keep artifact small)
        pred_cols = ["segment", "target_quarter", "as_of", "kind", "days_since_release", "y_rate", "pred_rate", "rate_t3"]
        available_pred_cols = [c for c in pred_cols if c in preds_df.columns]
        preds_table = wandb.Table(dataframe=preds_df[available_pred_cols].head(500))
        wandb.log({"backtest_predictions": preds_table})

        # Save model artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            model_path = tmpdir_path / "model.pkl"
            card_path = tmpdir_path / "model_card.json"
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            with open(card_path, "w") as f:
                json.dump(model_card, f, indent=2, default=str)

            artifact = wandb.Artifact(
                name="unemployment-nowcast",
                type="model",
                description="Pooled LightGBM for Swiss ILO unemployment nowcast",
                metadata=model_card,
            )
            artifact.add_file(str(model_path), name="model.pkl")
            artifact.add_file(str(card_path), name="model_card.json")
            run.log_artifact(artifact)
            artifact.wait()

            # Champion promotion: promote if no champion exists or new MAE < champion MAE
            new_mae = model_card["backtest_metrics"].get("mae_all_a_segments", float("inf"))
            champion_mae = _read_champion_mae()

            registry_path = f"wandb-registry-model/{WANDB_REGISTRY_COLLECTION}"
            if new_mae < champion_mae:
                run.link_artifact(artifact, registry_path, aliases=["latest", "champion"])
                promoted = True
                promotion_reason = f"new MAE {new_mae:.4f} < champion MAE {champion_mae:.4f}"
            else:
                run.link_artifact(artifact, registry_path, aliases=["latest"])
                promotion_reason = f"not promoted: new MAE {new_mae:.4f} >= champion MAE {champion_mae:.4f}"

        run.summary["promoted"] = promoted
        run.summary["promotion_reason"] = promotion_reason
        wandb_url = run.url

    print(f"W&B run: {wandb_url}")
    print(f"Promotion: {promotion_reason}")
    return promoted, promotion_reason


def _read_champion_mae() -> float:
    """Read the current champion's all-A MAE from the W&B registry.

    Fetches the artifact directly by alias so the registry path and alias are
    resolved in one API call. Returns inf when no champion exists yet; raises
    on any other error (auth, network) so problems are visible immediately.
    """
    import wandb

    # Pin the entity: without it the API uses the account's default team, which may be in another org
    api = wandb.Api(overrides={"entity": WANDB_ENTITY})
    path = f"{WANDB_ORG}/wandb-registry-model/{WANDB_REGISTRY_COLLECTION}:champion"
    try:
        art = api.artifact(path)
    except wandb.errors.CommError as exc:
        msg = str(exc).lower()
        if "not found" in msg or "does not exist" in msg:
            return float("inf")  # collection or alias does not exist yet
        raise  # auth / network errors propagate loudly
    champ_backtest = (art.metadata or {}).get("backtest_metrics", {})
    return float(champ_backtest.get("mae_all_a_segments", float("inf")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use local data/ feature store")
    parser.add_argument("--feature-version", metavar="V", help="feature version to load (default: latest)")
    parser.add_argument("--no-wandb", action="store_true", help="skip W&B logging, write to data/models/ only")
    args = parser.parse_args()
    run(offline=args.offline, feature_version=args.feature_version, no_wandb=args.no_wandb)


if __name__ == "__main__":
    main()
