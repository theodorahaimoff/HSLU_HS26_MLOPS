"""The nowcast model, used by the training and the inference pipeline (one code path, no training/serving skew).

A model has one or more members, each a LightGBM regressor with its own feature columns. All members predict the
year-on-year change; the model's prediction is their mean (D20). Forecast = rate one year earlier + change (D6).
"""

from dataclasses import dataclass

import pandas as pd

CATEGORICAL = ["gender", "nationality", "age_group", "status_t"]


def prepare_features(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select the feature columns and mark the categorical ones. LightGBM keeps the category codes of the training."""
    missing = [c for c in columns if c not in rows.columns]
    if missing:
        raise ValueError(f"the feature version lacks columns the model was trained on: {missing}")
    out = rows[columns].copy()
    for col in CATEGORICAL:
        if col in out.columns:
            out[col] = out[col].astype("category")
    return out


@dataclass
class NowcastModel:
    members: dict  # name -> fitted regressor
    columns: dict[str, list[str]]  # name -> feature columns of that member

    def member_forecasts(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Forecast of the rate in %, one column per member."""
        return pd.DataFrame(
            {
                name: rows["rate_t3"] + model.predict(prepare_features(rows, self.columns[name]))
                for name, model in self.members.items()
            },
            index=rows.index,
        )

    def forecast(self, rows: pd.DataFrame) -> pd.Series:
        return self.member_forecasts(rows).mean(axis=1)


def fit_model(rows: pd.DataFrame, recipe: dict) -> NowcastModel:
    import lightgbm as lgb  # only in the train group (D8)

    members = {}
    for name, columns in recipe["members"].items():
        members[name] = lgb.LGBMRegressor(**recipe["params"]).fit(prepare_features(rows, columns), rows["y_yoy"].values)
    return NowcastModel(members=members, columns=dict(recipe["members"]))


def recipe_from_card(card: dict) -> dict:
    """Recipe of a registered model. Cards from MS3 have no recipe, but name the parameters and columns."""
    if "recipe" in card:
        return card["recipe"]
    if "params" in card and "feature_columns" in card:
        return {"name": "with_macro", "params": card["params"], "members": {"with_macro": card["feature_columns"]}}
    raise ValueError("the model card names no parameters and feature columns, so the model cannot be compared")
