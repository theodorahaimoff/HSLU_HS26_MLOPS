"""Review point A1 (MS3): how much does a revision of past WEA values move the forecast?

    uv run python -m src.training_pipeline.wea_revision                      # second download from the bucket
    uv run python -m src.training_pipeline.wea_revision --second <file.csv>  # or a local file

One forecast date, one model, the same SAKE and inflation values; only the WEA download differs. Weeks that are only
in the later download are dropped, so the difference comes from revised values and not from newer ones.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.common.feature_store import newest_rows
from src.common.model import fit_model
from src.common.storage import get_store
from src.feature_pipeline.config import SNAPSHOT_DATE
from src.feature_pipeline.features import backfill, feature_columns
from src.feature_pipeline.sources import parse_lik, parse_sake, parse_wea, pull_all, sake_release_dates
from src.training_pipeline.config import load_config, make_recipe
from src.training_pipeline.train import labelled_rows

SECOND_DOWNLOAD = "raw/wea/2026-10-25.csv"


def compare(first: bytes, second: bytes, as_of: str = SNAPSHOT_DATE) -> pd.DataFrame:
    """Forecast of every segment and model with each of the two downloads, in %."""
    pulls = pull_all(offline=True)  # SAKE and inflation: the committed snapshots of the same day
    sake, lik = parse_sake(pulls["sake"][0]), parse_lik(pulls["lik"][0], as_of)
    releases = sake_release_dates(sake["quarter"], pd.DataFrame(columns=["source", "published", "latest_period"]))
    sake["available_from"] = sake["quarter"].map(releases)

    wea_first, wea_second = parse_wea(first, as_of), parse_wea(second, as_of)
    wea_second = wea_second[wea_second["date"].isin(wea_first["date"])]

    features = backfill(sake, wea_first, lik, releases, as_of)
    recipe = make_recipe(load_config(), feature_columns(features), served="average")
    model = fit_model(labelled_rows(features), recipe)  # trained once, on the first download

    out = {}
    for name, wea in {"first": wea_first, "second": wea_second}.items():
        rows = newest_rows(backfill(sake, wea, lik, releases, as_of)).set_index("segment")
        out[f"wea_13w_{name}"] = rows["wea_13w"]
        out[f"average_{name}"] = model.forecast(rows)
        out[f"with_macro_{name}"] = model.member_forecasts(rows)["with_macro"]
    table = pd.DataFrame(out)
    for column in ("wea_13w", "average", "with_macro"):
        table[f"{column}_change"] = table[f"{column}_second"] - table[f"{column}_first"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--second", type=Path, help=f"local CSV instead of {SECOND_DOWNLOAD} in the bucket")
    args = parser.parse_args()
    second = args.second.read_bytes() if args.second else get_store().read(SECOND_DOWNLOAD)
    table = compare(pull_all(offline=True)["wea"][0], second)

    print(f"forecast date {SNAPSHOT_DATE}, WEA downloads of {SNAPSHOT_DATE} and {args.second or SECOND_DOWNLOAD}")
    print(f"wea_13w: {table['wea_13w_first'].iloc[0]:.3f} -> {table['wea_13w_second'].iloc[0]:.3f}\n")
    columns = [f"{model}_{x}" for model in ("average", "with_macro") for x in ("first", "second", "change")]
    print(table.loc[["National total"], columns].round(3).to_string())
    for model in ("average", "with_macro"):
        change = table[f"{model}_change"].abs()
        print(f"{model}: mean change over 45 segments {change.mean():.3f} pp, largest {change.max():.3f} pp ({change.idxmax()})")


if __name__ == "__main__":
    main()
