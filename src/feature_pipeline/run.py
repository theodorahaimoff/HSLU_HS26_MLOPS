"""Feature pipeline: pull, store raw, parse, validate, build features, check, store a new version.

uv run python -m src.feature_pipeline.run             # live, writes to GCS if GCS_BUCKET is set
uv run python -m src.feature_pipeline.run --offline   # snapshots in tests/fixtures/, writes to data/
"""

import argparse
import os
from datetime import UTC, datetime

from src.common.config import git_commit
from src.common.feature_store import LABEL_COLUMNS, write_version
from src.common.storage import get_store
from src.feature_pipeline import config as cfg
from src.feature_pipeline.features import backfill, check_features, feature_columns
from src.feature_pipeline.pull_log import needs_training, record_pulls
from src.feature_pipeline.sources import (
    parse_lik,
    parse_sake,
    parse_wea,
    pull_all,
    sake_release_dates,
    validate_sources,
)


def run(offline: bool = False) -> str:
    now = datetime.now(UTC)
    # A1: version = run timestamp so a second run on the same day keeps the first
    run_date = cfg.SNAPSHOT_DATE if offline else now.strftime("%Y-%m-%d")
    version = cfg.SNAPSHOT_DATE if offline else now.strftime("%Y-%m-%dT%H%M%SZ")
    store = get_store(offline)
    print(f"run date {run_date} | version {version} | {'offline' if offline else 'live'} | storage {store.uri('')}")

    # 1 · Pull and store every pull with its download date (D5); A1: timestamp in raw filename
    pulls = pull_all(offline)
    raw_stamp = cfg.SNAPSHOT_DATE if offline else now.strftime("%Y-%m-%dT%H%M%SZ")
    log, this_run = record_pulls(store, pulls, raw_stamp)
    new_sake = needs_training(store, this_run)  # D22: stays true until a model was trained on this release
    for _, row in this_run.iterrows():
        print(f"  {row['source']:4}  latest {row['latest_period']:10}  new: {row['is_new']:5}  {row['file']}")

    # 2 · Parse and validate
    sake = parse_sake(pulls["sake"][0])
    wea = parse_wea(pulls["wea"][0], run_date)
    lik = parse_lik(pulls["lik"][0], run_date)
    releases = sake_release_dates(sake["quarter"], log)
    sake["available_from"] = sake["quarter"].map(releases)
    validate_sources(sake, wea, lik, run_date)

    # 3–4 · Features: backfill since 2011 plus month-end rows and refresh rows for the run date
    features = backfill(sake, wea, lik, releases, run_date)

    # 5 · Leakage and completeness checks
    check_features(features, sake, wea, lik, releases, run_date)

    # 6 · Store a new version (parquet first, manifest last: A1)
    manifest = {
        "version": version,
        "run_date": run_date,
        "created": now.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "offline": offline,
        "rows": len(features),
        "feature_columns": feature_columns(features),
        "label_columns": LABEL_COLUMNS,
        "new_sake_release": bool(new_sake),
        "lags_days": {"sake": cfg.SAKE_LAG_DAYS, "wea": cfg.WEA_LAG_DAYS, "lik": cfg.LIK_LAG_DAYS},
        "sources": this_run.set_index("source")[["sha256", "published", "latest_period", "download_date"]].to_dict(
            "index"
        ),
    }
    location = write_version(store, version, features, manifest)
    print(f"stored {location}: {len(features):,} rows, new SAKE release: {new_sake}")

    # A1 / Step 4: expose outputs so the GitHub Actions training job can consume them
    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as fh:
            fh.write(f"new_sake_release={'true' if new_sake else 'false'}\n")
            fh.write(f"feature_version={version}\n")

    return location


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use the snapshots in tests/fixtures/ and write to data/")
    run(offline=parser.parse_args().offline)


if __name__ == "__main__":
    main()
