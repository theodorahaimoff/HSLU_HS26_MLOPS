"""Where the forecasts and the monitoring results are kept, next to the feature store.

    forecasts/run=<timestamp>/forecasts.parquet   one file per inference run, never changed: the prediction log (D13)
    forecasts/history.parquet                     all runs in one table, for the app and the monitor
    monitoring/run=<timestamp>/report.json        one drift report per run (E4)
    monitoring/history.parquet                    one row per report, for the app
"""

import io
import json

import pandas as pd

from src.common.storage import Store

FORECASTS = "forecasts"
MONITORING = "monitoring"


def _read(store: Store, key: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(store.read(key))) if store.exists(key) else pd.DataFrame()


def _write(store: Store, key: str, table: pd.DataFrame) -> None:
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    store.write(key, buffer.getvalue())


def _append(store: Store, key: str, rows: pd.DataFrame) -> None:
    """Add rows; a repeated run replaces its own rows. The workflow never runs twice at once."""
    history = _read(store, key)
    if not history.empty:
        history = history[~history["run"].isin(rows["run"])]
        rows = pd.concat([history, rows], ignore_index=True) if not history.empty else rows
    _write(store, key, rows)


def write_forecasts(store: Store, run: str, forecasts: pd.DataFrame) -> str:
    key = f"{FORECASTS}/run={run}/forecasts.parquet"
    _write(store, key, forecasts)
    _append(store, f"{FORECASTS}/history.parquet", forecasts)
    return store.uri(key)


def load_forecast_history(store: Store) -> pd.DataFrame:
    return _read(store, f"{FORECASTS}/history.parquet")


def write_report(store: Store, run: str, report: dict, summary: dict) -> str:
    key = f"{MONITORING}/run={run}/report.json"
    store.write(key, json.dumps(report, indent=2, default=str).encode())
    _append(store, f"{MONITORING}/history.parquet", pd.DataFrame([{"run": run} | summary]))
    return store.uri(key)


def load_monitoring_history(store: Store) -> pd.DataFrame:
    return _read(store, f"{MONITORING}/history.parquet")
