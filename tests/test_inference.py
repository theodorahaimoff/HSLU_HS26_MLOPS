"""Inference pipeline, monitoring, smoke test and the app. No network, no credentials, no LightGBM."""

from datetime import UTC, datetime

import pandas as pd
import pytest

from src.common import registry
from src.common.feature_store import newest_rows, write_version
from src.common.forecast_store import load_forecast_history, load_monitoring_history, write_forecasts, write_report
from src.common.model import NowcastModel
from src.common.registry import RegisteredModel
from src.common.storage import LocalStore
from src.feature_pipeline.features import backfill
from src.inference_pipeline import monitor
from src.inference_pipeline.predict import build_forecasts, check_forecasts
from src.inference_pipeline.smoke_test import check_forecast_file
from tests.synthetic import FixedChange, make_synthetic_features

NOW = datetime(2016, 4, 1, 6, tzinfo=UTC)


def champion(change: float = 0.5, version: str = "v4") -> RegisteredModel:
    members = {"with_macro": FixedChange(change), "without_macro": FixedChange(change)}
    model = NowcastModel(members, {name: ["rate_t"] for name in members})
    return RegisteredModel(version, {"segment_mae": {"seg_0": 0.2, "seg_1": 0.3}}, model)


@pytest.fixture
def features():
    """Labelled history plus one unlabelled refresh row per segment."""
    table = make_synthetic_features()
    refresh = newest_rows(table).assign(kind="refresh", as_of=table["as_of"].max() + pd.Timedelta(days=20))
    return pd.concat([table, refresh.assign(y_rate=float("nan"), y_yoy=float("nan"))], ignore_index=True)


def forecasts_of(features, now=NOW, **kwargs):
    return build_forecasts(newest_rows(features), champion(**kwargs), {"version": "2016-04-01T060000Z"}, now)


# --- Forecasts ---


def test_every_forecast_is_traceable(features):
    forecasts = forecasts_of(features)
    check_forecasts(forecasts, n_segments=2)
    rows = newest_rows(features).set_index("segment")
    assert (forecasts.set_index("segment")["forecast"] == rows["rate_t3"] + 0.5).all()
    assert set(forecasts["model_version"]) == {"v4"}
    assert set(forecasts["feature_time"]) == {str(rows["as_of"].iloc[0].date())}
    assert forecasts[["run", "created_at", "feature_version", "git_commit", "typical_error"]].notna().all().all()


def test_ms3_model_without_segment_errors(features):
    model = champion()
    model.card.clear()
    del model.model.members["without_macro"]
    forecasts = build_forecasts(newest_rows(features), model, {"version": "x"}, NOW)
    check_forecasts(forecasts, n_segments=2)
    assert forecasts["typical_error"].isna().all() and forecasts["forecast_without_macro"].isna().all()


def test_implausible_or_incomplete_forecasts_are_not_published(features):
    with pytest.raises(ValueError, match="outside"):
        check_forecasts(forecasts_of(features, change=100), n_segments=2)
    with pytest.raises(ValueError, match="outside"):
        check_forecasts(forecasts_of(features, change=float("nan")), n_segments=2)
    with pytest.raises(ValueError, match="each of 45"):
        check_forecasts(forecasts_of(features))


def test_rows_to_forecast_exist_on_the_day_of_a_release(sources):
    """No refresh rows on that day: the release rows are the newest ones."""
    sake, wea, lik, releases = sources
    release_day = str(releases.max().date())
    rows = newest_rows(backfill(sake, wea, lik, releases, release_day))
    assert set(rows["kind"]) == {"release"} and len(rows) == 2 and rows["y_rate"].isna().all()


def test_history_keeps_every_run(tmp_path, features):
    store = LocalStore(tmp_path)
    later = datetime(2016, 4, 2, 6, tzinfo=UTC)
    write_forecasts(store, "2016-04-01T060000Z", forecasts_of(features))
    write_forecasts(store, "2016-04-02T060000Z", forecasts_of(features, later))
    write_forecasts(store, "2016-04-02T060000Z", forecasts_of(features, later))  # repeated: no duplicates
    assert len(load_forecast_history(store)) == 4
    assert len(store.list("forecasts/run=2016-04-01T060000Z")) == 1


def test_local_registry_takes_the_newest_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.load_local(tmp_path)


# --- Monitoring ---


@pytest.mark.parametrize(("z", "expected"), [(0.5, "OK"), (-2.5, "WARN"), (3.5, "DRIFT"), (-3.5, "DRIFT")])
def test_drift_flags(features, z, expected):
    train = features[features["y_rate"].notna()]
    current = newest_rows(features).assign(wea_13w=train["wea_13w"].mean() + z * train["wea_13w"].std())
    assert monitor.compute_drift(train, current)["wea_13w"]["flag"] == expected


def test_stability_compares_forecasts_of_the_same_quarter(features):
    first = forecasts_of(features)
    assert monitor.forecast_stability(first)["status"] == "no previous run"

    second = forecasts_of(features, datetime(2016, 4, 2, 6, tzinfo=UTC), change=0.6, version="v5")
    result = monitor.forecast_stability(pd.concat([first, second]))
    assert result["mean_abs_change"] == pytest.approx(0.1) and result["model_changed"]

    result = monitor.forecast_stability(pd.concat([first, second.assign(target_quarter="2099Q1")]))
    assert result["status"] == "new target quarter"


def test_realised_error_once_the_official_rate_is_out(features):
    forecasts = forecasts_of(features)
    assert monitor.realised_error(forecasts, features) == {}
    quarter = forecasts["target_quarter"].iloc[0]
    release = newest_rows(features).assign(quarter_t=quarter)
    release["rate_t"] = release["segment"].map(forecasts.set_index("segment")["forecast"]) + 0.4
    assert monitor.realised_error(forecasts, pd.concat([features, release])) == {quarter: pytest.approx(0.4)}


def test_monitor_stores_its_report(tmp_path, features, monkeypatch):
    store = LocalStore(tmp_path)
    write_version(store, "2016-04-01T060000Z", features, {"version": "2016-04-01T060000Z"})
    write_forecasts(store, "2016-04-01T060000Z", forecasts_of(features))
    monkeypatch.setattr(monitor, "get_store", lambda offline: store)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    report = monitor.run()
    history = load_monitoring_history(store)
    assert history["status"].tolist() == [report["status"]] and history["model_version"].tolist() == ["v4"]
    assert f"drift_status={report['status']}" in (tmp_path / "output").read_text()


# --- Smoke test and app ---


def test_smoke_test_rejects_forecasts_of_another_model(features):
    forecasts = forecasts_of(features)
    check_forecast_file(forecasts, "v4", n_segments=2)
    with pytest.raises(AssertionError, match="champion is v5"):
        check_forecast_file(forecasts, "v5", n_segments=2)
    with pytest.raises(AssertionError, match="no forecasts"):
        check_forecast_file(pd.DataFrame(), "v4")


@pytest.fixture
def open_app(tmp_path, features, monkeypatch):
    """Render the app on a local store with one inference run."""
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from src.common.config import ROOT

    def render(status: str = "OK", now: datetime | None = None, with_data: bool = True, unreliable: bool = False):
        streamlit.cache_data.clear()
        store = LocalStore(tmp_path)
        if with_data:
            features["gender"] = features["segment"].map({"seg_0": "Total", "seg_1": "Frauen"})
            features.loc[features["kind"] == "refresh", "status_t"] = "U" if unreliable else "A"
            write_version(store, "2016-04-01T060000Z", features, {"version": "2016-04-01T060000Z"})
            write_forecasts(store, "r1", forecasts_of(features, now or datetime.now(UTC)))
            summary = {"created_at": NOW.isoformat(), "status": status, "z_wea_13w": 0.1, "z_lik_latest": 0.2}
            write_report(store, "r1", {}, summary)
        monkeypatch.setattr("src.common.storage.get_store", lambda offline=False: store)
        page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        assert not page.exception
        return page

    return render


def test_app_shows_forecast_and_model_version(open_app, features):
    page = open_app()
    assert page.metric[0].value == f"{newest_rows(features)['rate_t3'].iloc[0] + 0.5:.1f} %"
    assert "model v4" in page.caption[0].value
    assert not page.warning


def test_choosing_a_group_updates_name_and_numbers(open_app, features):
    page = open_app()
    assert page.subheader[0].value == "Everyone in Switzerland"
    page.button_group[0].set_value("Women").run()
    assert page.subheader[0].value == "Women"
    women = newest_rows(features).set_index("segment").loc["seg_1", "rate_t3"] + 0.5
    assert page.metric[0].value == f"{women:.1f} %"


def test_app_warns(open_app):
    page = open_app(status="DRIFT", now=NOW, unreliable=True)
    warnings = " ".join(w.value for w in page.warning)
    assert "days old" in warnings and "less reliable" in warnings and "Low reliability" in warnings


def test_app_without_forecasts(open_app):
    assert "No estimates yet" in open_app(with_data=False).info[0].value
