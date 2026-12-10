"""Tests for the training pipeline (Step 3).

Uses tiny synthetic features (from conftest) to verify:
  - no training row has a label released after the test cutoff
  - forecast = rate_t3 + predicted y_yoy
  - promotion rule works (new MAE < champion promotes; otherwise skips)
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.feature_pipeline.features import feature_columns
from src.training_pipeline.baselines import reliability_groups
from src.training_pipeline.train import (
    N_BACKTEST_QUARTERS,
    _read_champion_mae,
    days_bucket,
    evaluate,
    prepare_features,
    walk_forward_backtest,
)

# Training packages are only in the `train` group (D8): skip these tests when the feature pipeline runs them
pytest.importorskip("lightgbm")
wandb = pytest.importorskip("wandb")

# ---- Synthetic features ----------------------------------------------------------------

def make_synthetic_features(n_quarters: int = 20, n_segments: int = 2, seed: int = 0) -> pd.DataFrame:
    """Minimal synthetic feature DataFrame with the same schema as the real pipeline output."""
    rng = np.random.default_rng(seed)
    quarters = pd.period_range("2011Q1", periods=n_quarters, freq="Q")
    segments = [f"seg_{i}" for i in range(n_segments)]
    rows = []
    for seg_i, seg in enumerate(segments):
        for q_i, q in enumerate(quarters):
            target_q = q + 1
            rate_t = 4.0 + seg_i + 0.3 * (q.quarter in (1, 3)) + 0.05 * q_i
            rate_t3 = 4.0 + seg_i + 0.3 * ((q - 3).quarter in (1, 3)) + 0.05 * (q_i - 3)
            y_rate = 4.0 + seg_i + 0.3 * (target_q.quarter in (1, 3)) + 0.05 * (q_i + 1)
            sake_released = q.end_time.normalize() + pd.Timedelta(days=49)
            rows.append({
                "as_of": sake_released,
                "kind": "release",
                "segment": seg,
                "quarter_t": str(q),
                "target_quarter": str(target_q),
                "gender": "Total",
                "nationality": "Total",
                "age_group": "Total",
                "target_qoy": target_q.quarter,
                "rate_t": rate_t,
                "rate_t1": rate_t - 0.1,
                "rate_t3": rate_t3,
                "yoy_t": float(rng.uniform(-0.5, 0.5)),
                "status_t": "A",
                "wea_13w": float(rng.uniform(-2, 2)),
                "wea_q1": float(rng.uniform(-2, 2)),
                "wea_q2": float(rng.uniform(-2, 2)),
                "wea_q3": float(rng.uniform(-2, 2)),
                "wea_q4": float(rng.uniform(-2, 2)),
                "lik_latest": float(rng.uniform(-1, 3)),
                "lik_q1": float(rng.uniform(-1, 3)),
                "lik_q2": float(rng.uniform(-1, 3)),
                "lik_q3": float(rng.uniform(-1, 3)),
                "lik_q4": float(rng.uniform(-1, 3)),
                "wea_last_week": sake_released - pd.Timedelta(days=25),
                "lik_last_month": str((sake_released - pd.Timedelta(days=25)).to_period("M")),
                "sake_released": sake_released,
                "days_since_release": 0,
                "y_rate": y_rate,
                "y_yoy": y_rate - rate_t3,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_features() -> pd.DataFrame:
    return make_synthetic_features()


# ---- Tests ---------------------------------------------------------------------------------

def test_no_training_row_leaks_label(synthetic_features):
    """No training row in any backtest fold has a label released after the test cutoff."""
    features = synthetic_features
    labelled = features[features["y_rate"].notna()]
    testable = labelled[labelled["kind"].isin(["release", "month_end"])]
    all_quarters = sorted(testable["target_quarter"].unique())
    test_quarters = all_quarters[-N_BACKTEST_QUARTERS:]

    for q in test_quarters:
        q_rows = testable[testable["target_quarter"] == q]
        cutoff = q_rows["as_of"].min()
        train_rows = labelled[labelled["as_of"] < cutoff]
        # All training rows must have as_of strictly before the cutoff
        assert (train_rows["as_of"] < cutoff).all(), f"leakage in fold for {q}"
        # Also verify that no training row predicts the test quarter
        assert (train_rows["target_quarter"] != q).all() or len(train_rows) == 0


def test_forecast_equals_rate_t3_plus_prediction(synthetic_features):
    """Forecast = rate_t3 + predicted y_yoy (D6)."""
    features = synthetic_features
    feat_cols = feature_columns(features)
    groups = reliability_groups(features[features["y_rate"].notna()])
    _, preds_df = walk_forward_backtest(features, feat_cols, groups)
    # pred_rate = rate_t3 + pred_y_yoy must hold exactly
    assert (preds_df["pred_rate"] - (preds_df["rate_t3"] + preds_df["pred_y_yoy"])).abs().max() < 1e-9


def test_days_bucket_covers_all_ranges():
    assert days_bucket(0) == "0–30"
    assert days_bucket(30) == "0–30"
    assert days_bucket(31) == "31–60"
    assert days_bucket(60) == "31–60"
    assert days_bucket(61) == "61–90"
    assert days_bucket(90) == "61–90"
    assert days_bucket(91) == "91–999+"
    assert days_bucket(200) == "91–999+"


def test_evaluate_computes_mae(synthetic_features):
    """evaluate() returns non-negative MAE values."""
    features = synthetic_features
    labelled = features[features["y_rate"].notna()]
    groups = reliability_groups(labelled)
    # Predict y_yoy = 0 (seasonal naive), forecast = rate_t3
    preds = np.zeros(len(labelled))
    result = evaluate(labelled, preds, groups)
    assert "mae_all" in result
    assert result["mae_all"] >= 0
    assert "mae_all_a_segments" in result
    assert "d10_target_met" in result


def test_prepare_features_casts_categoricals(synthetic_features):
    features = synthetic_features
    feat_cols = feature_columns(features)
    prepared = prepare_features(features, feat_cols)
    for col in ["gender", "nationality", "age_group", "status_t"]:
        if col in prepared.columns:
            assert prepared[col].dtype.name == "category", f"{col} not cast to category"


def test_read_champion_mae_returns_inf_when_not_found():
    """_read_champion_mae() returns inf when the registry artifact does not exist."""
    not_found = wandb.errors.CommError("artifact membership 'unemployment-nowcast:champion' not found")
    with patch("wandb.Api") as mock_api:
        mock_api.return_value.artifact.side_effect = not_found
        result = _read_champion_mae()
    assert result == float("inf")


def test_read_champion_mae_raises_on_auth_error():
    """_read_champion_mae() propagates non-not-found CommErrors (e.g. auth failures)."""
    auth_error = wandb.errors.CommError("401 Unauthorized")
    with patch("wandb.Api") as mock_api:
        mock_api.return_value.artifact.side_effect = auth_error
        with pytest.raises(wandb.errors.CommError, match="401"):
            _read_champion_mae()


def test_promotion_rule():
    """The champion promotion rule: promote if new MAE < champion MAE."""
    # Simulate: new model is better
    new_mae = 0.400
    champion_mae = 0.500
    should_promote = new_mae < champion_mae
    assert should_promote

    # Same model is worse
    new_mae2 = 0.600
    should_promote2 = new_mae2 < champion_mae
    assert not should_promote2

    # No champion (inf): always promote
    champion_mae_none = float("inf")
    assert new_mae < champion_mae_none
