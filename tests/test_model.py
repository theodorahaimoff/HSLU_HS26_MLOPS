"""The shared model, the training pipeline and the promotion gate."""

import numpy as np
import pandas as pd
import pytest

from src.common.model import NowcastModel, prepare_features, recipe_from_card
from src.feature_pipeline.features import feature_columns
from src.training_pipeline.config import load_config, make_recipe
from src.training_pipeline.promotion import decide
from tests.synthetic import FixedChange, make_synthetic_features


@pytest.fixture
def features():
    return make_synthetic_features()


# --- Model and config ---


def test_forecast_is_rate_one_year_earlier_plus_mean_predicted_change(features):
    model = NowcastModel({"a": FixedChange(0.2), "b": FixedChange(0.4)}, {"a": ["rate_t"], "b": ["rate_t"]})
    np.testing.assert_allclose(model.forecast(features), features["rate_t3"] + 0.3)


def test_missing_feature_column_is_named(features):
    with pytest.raises(ValueError, match="new_column"):
        prepare_features(features, ["rate_t", "new_column"])


def test_models_leave_out_their_feature_groups(features):
    recipe = make_recipe(load_config(), feature_columns(features), served="average")
    assert "wea_13w" in recipe["members"]["with_macro"] and "lik_latest" in recipe["members"]["with_macro"]
    assert not [c for c in recipe["members"]["without_macro"] if c.startswith(("wea_", "lik_"))]
    assert "rate_t3" in recipe["members"]["without_macro"]


def test_recipe_of_an_ms3_card():
    recipe = recipe_from_card({"params": {"num_leaves": 3}, "feature_columns": ["rate_t"]})
    assert recipe["members"] == {"with_macro": ["rate_t"]}
    with pytest.raises(ValueError, match="cannot be compared"):
        recipe_from_card({})


# --- Promotion gate (D21) ---


@pytest.mark.parametrize(
    ("candidate", "champion", "new_quarter", "promote"),
    [
        (0.50, None, True, True),  # first model
        (0.50, 0.54, False, True),  # better
        (0.56, 0.54, True, False),  # worse, even with a new quarter
        (0.54, 0.54, True, True),  # the normal retrain: same recipe, one more quarter
        (0.54, 0.54, False, False),  # nothing new
        (0.70, None, True, False),  # worse than the naive baseline
        (0.70, 0.80, True, False),  # better than the champion, but worse than the naive baseline
        (float("nan"), None, True, False),
    ],
)
def test_promotion(candidate, champion, new_quarter, promote):
    quarters = ["2026Q1", "2026Q2"]
    decision = decide(candidate, 0.63, champion, quarters + ["2026Q3"] * new_quarter, quarters)
    assert decision.promote is promote, decision.reason


# --- Training (needs the train group) ---


def test_no_training_row_knows_the_test_quarter(features):
    pytest.importorskip("lightgbm")
    from src.training_pipeline.train import period, training_rows

    for quarter in period(features, 12):
        train = training_rows(features, quarter)
        first_forecast = features.loc[features["target_quarter"] == quarter, "as_of"].min()
        assert len(train) and (train["as_of"] < first_forecast).all()
        # Labels: the newest one belongs to the quarter before the test quarter
        assert train["target_quarter"].max() == str(pd.Period(quarter) - 1)


def test_labels_of_later_quarters_do_not_change_a_forecast(features):
    pytest.importorskip("lightgbm")
    from src.training_pipeline.train import backtest, period

    recipe = make_recipe(load_config(), feature_columns(features))
    quarter = period(features, 3)[0]
    changed = features.copy()
    changed.loc[changed["target_quarter"] >= quarter, ["y_rate", "y_yoy"]] += 10
    before, after = (backtest(f, recipe, [quarter])["pred_rate"] for f in (features, changed))
    pd.testing.assert_series_equal(before, after)


def test_gate_compares_on_the_same_rows(features, monkeypatch):
    """E2: the MAE stored with the champion is ignored, its recipe is measured again."""
    pytest.importorskip("lightgbm")
    from src.common.registry import RegisteredModel
    from src.training_pipeline import train

    config = load_config()
    recipe = make_recipe(config, feature_columns(features))
    quarters = train.period(features, 4)
    card = {"recipe": recipe, "config": config, "label_quarters": quarters}
    champion = RegisteredModel("v1", {"recipe": recipe, "label_quarters": quarters[:-1], "backtest_metrics": {"mae": 0.0001}})
    monkeypatch.setattr(train, "read_champion", lambda: champion)
    rows = train.backtest(features, recipe, quarters)
    mae = train.evaluate(rows, train.reliability_groups(features), 0.535)["mae_all_a_segments"]
    decision = train.gate(features, mae, mae + 1, quarters, card)
    assert decision.promote and "new quarters" in decision.reason
    assert card["compared_with"] == {"version": "v1", "mae_all_a_segments": pytest.approx(mae)}


# --- Registry (needs the train group) ---


@pytest.fixture
def api(monkeypatch):
    """wandb.Api with an `artifact` method that raises whatever the test sets."""
    wandb = pytest.importorskip("wandb")

    class Api:
        error = "not found"

        def __init__(self, overrides=None):
            pass

        def artifact(self, path):
            raise wandb.errors.CommError(self.error)

    monkeypatch.setattr(wandb, "Api", Api)
    return Api


def test_no_champion_yet(api):
    from src.common.registry import load_champion, read_champion

    assert read_champion() is None
    with pytest.raises(RuntimeError, match="no champion"):
        load_champion()


def test_login_error_is_not_read_as_no_champion(api):
    from src.common.registry import read_champion

    api.error = "401 Unauthorized"
    with pytest.raises(Exception, match="401"):
        read_champion()


def test_empty_wandb_variables_fall_back_to_the_project(monkeypatch):
    from src.common.registry import wandb_settings

    for name in ("WANDB_ENTITY", "WANDB_PROJECT", "WANDB_ORG"):
        monkeypatch.setenv(name, "")
    assert all(wandb_settings().values())


def test_wea_revision_ignores_new_weeks_and_measures_changed_ones():
    pytest.importorskip("lightgbm")
    from src.feature_pipeline.sources import read_snapshot
    from src.training_pipeline.wea_revision import compare

    first = read_snapshot("wea")
    newer = first + b"seco_wwa,indicator,csa,2026-09-28,5.0\n"
    assert (compare(first, newer).filter(like="_change") == 0).all().all()

    lines = first.decode().splitlines()
    revised = [f"{line.rsplit(',', 1)[0]},9.0" if ",2026-0" in line and line.startswith("seco_wwa,") else line for line in lines]
    assert compare(first, "\n".join(revised).encode())["wea_13w_change"].iloc[0] > 1
