"""Smoke test of a deployed app (D13): does it answer, and does it show forecasts of the current champion?

    uv run python -m src.inference_pipeline.smoke_test https://<app-url>

Streamlit has no endpoint for the model version. The app only shows what is in the forecast file, so the file is
compared with the registry, and the page itself is rendered once with the real data.
"""

import sys
import time

import pandas as pd
import requests

from src.common.config import ROOT
from src.common.forecast_store import load_forecast_history
from src.common.registry import read_champion
from src.common.storage import get_store
from src.feature_pipeline.config import N_SEGMENTS


def check_url(url: str, attempts: int = 10, wait: int = 6) -> None:
    """Streamlit's health endpoint. Retries, because a new instance needs some seconds to start."""
    last = "no attempt"
    for _ in range(attempts):
        try:
            response = requests.get(f"{url.rstrip('/')}/_stcore/health", timeout=30)
            if response.status_code == 200 and response.text.strip() == "ok":
                return
            last = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last = type(exc).__name__
        time.sleep(wait)
    raise AssertionError(f"{url} is not healthy: {last}")


def check_forecast_file(history: pd.DataFrame, champion_version: str, n_segments: int = N_SEGMENTS) -> None:
    if history.empty:
        raise AssertionError("no forecasts stored yet: run the inference pipeline first")
    newest = history[history["run"] == history["run"].max()]
    if len(newest) != n_segments:
        raise AssertionError(f"the newest run has {len(newest)} forecasts instead of {n_segments}")
    served = set(newest["model_version"])
    if served != {champion_version}:
        raise AssertionError(f"forecasts come from {served}, but the champion is {champion_version}: run the inference pipeline")


def check_page() -> None:
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    if page.exception or page.error:
        raise AssertionError(f"the page shows an error: {[e.value for e in [*page.exception, *page.error]]}")


def main() -> None:
    check_url(sys.argv[1])
    champion = read_champion()
    if champion is None:
        raise AssertionError("no champion in the registry")
    check_forecast_file(load_forecast_history(get_store()), champion.version)
    check_page()
    print(f"ok: the app answers and shows forecasts of champion {champion.version}")


if __name__ == "__main__":
    main()
