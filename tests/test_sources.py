import pandas as pd
import pytest

from src.feature_pipeline import config as cfg
from src.feature_pipeline.sources import (
    SourceError,
    parse_lik,
    parse_quarter,
    parse_sake,
    parse_wea,
    sake_release_dates,
    validate_sources,
)
from tests.conftest import QUARTERS, RUN_DATE


def test_parse_quarter_spellings():
    for text in ["2024-Q1", "2024Q1", "2024 T1", "2024-Q01"]:
        assert parse_quarter(text) == pd.Period("2024Q1", freq="Q")
    assert parse_quarter("2024-M01") is pd.NaT


def test_parse_sake_keeps_quarterly_scope(sake_csv):
    sake = parse_sake(sake_csv)
    assert set(sake["segment"]) == {"National total", "Frauen · Alle · Alle Alter"}
    assert sake["quarter"].min() == cfg.START_QUARTER  # 2009Q4 dropped
    assert cfg.EXCLUDED_AGE not in set(sake["age_group"])
    assert len(sake) == 2 * len(QUARTERS)  # no monthly rows, no duplicates
    assert sake["rate"].notna().all()


def test_parse_wea_uses_seco_wwa_and_lag(wea_csv):
    wea = parse_wea(wea_csv, RUN_DATE)
    assert wea["value"].notna().all()  # structural gap dropped
    assert (wea["value"] < 99).all()  # pre-COVID series ignored
    old = wea[wea["date"] < "2014-01-01"]
    assert (old["available_from"] == old["date"] + pd.Timedelta(days=cfg.WEA_LAG_DAYS)).all()


def test_parse_wea_caps_availability_at_run_date(wea_csv):
    """Everything in today's file was available today (refresh rows use the newest week)."""
    wea = parse_wea(wea_csv, RUN_DATE)
    assert wea["available_from"].max() == pd.Timestamp(RUN_DATE)
    assert wea.loc[wea["date"].idxmax(), "available_from"] == pd.Timestamp(RUN_DATE)


def test_parse_lik_reads_yoy_inflation(lik_csv):
    lik = parse_lik(lik_csv, RUN_DATE)
    assert lik["month"].is_unique
    assert lik["value"].abs().max() <= 1  # VVP only, not the index (~100)
    jan = lik[lik["month"] == pd.Period("2012-01", freq="M")].iloc[0]
    assert jan["available_from"] == pd.Timestamp("2012-01-31") + pd.Timedelta(days=cfg.LIK_LAG_DAYS)


def test_release_dates_prefer_issued_date_from_log(sake_csv):
    sake = parse_sake(sake_csv)
    log = pd.DataFrame({"source": ["sake"], "published": ["2014-02-20"], "latest_period": ["2013Q4"]})
    releases = sake_release_dates(sake["quarter"], log)
    assert releases[pd.Period("2013Q4", freq="Q")] == pd.Timestamp("2014-02-20")
    assert releases[pd.Period("2013Q3", freq="Q")] == pd.Timestamp("2013-09-30") + pd.Timedelta(days=cfg.SAKE_LAG_DAYS)


def test_validate_sources_passes(sources, two_segments):
    sake, wea, lik, _ = sources
    validate_sources(sake, wea, lik, RUN_DATE)


def test_validate_sources_stops_on_missing_quarter(sources, two_segments):
    sake, wea, lik, _ = sources
    broken = sake.drop(sake.index[5])
    with pytest.raises(SourceError, match="missing quarters"):
        validate_sources(broken, wea, lik, RUN_DATE)


def test_validate_sources_stops_on_wrong_segment_count(sources):
    sake, wea, lik, _ = sources  # cfg.N_SEGMENTS is 45, the synthetic data has 2
    with pytest.raises(SourceError, match="expected 45 segments"):
        validate_sources(sake, wea, lik, RUN_DATE)


def test_pull_sake_takes_the_newest_csv_resource(monkeypatch, sake_csv):
    """A1: a new release published as a separate resource is found through CKAN, not through a fixed URL."""
    from src.feature_pipeline import sources

    package = {
        "resources": [
            {"id": "html", "format": "HTML", "issued": "2026-11-18T06:30:00", "url": "https://bfs/page"},
            {"id": "q2", "format": "CSV", "issued": "2026-08-18T06:30:00", "url": "https://bfs/q2.csv"},
            {"id": "q3", "format": "CSV", "issued": "2026-11-18T06:30:00", "download_url": "https://bfs/q3.csv"},
        ]
    }
    downloaded = []

    class Response:
        content = sake_csv

    package |= {"id": "new", "name": "sake-2026-q3", "url": "https://www.bfs.admin.ch/asset/de/ts-x-03.03.01.03a"}
    monkeypatch.setattr(sources, "ckan", lambda action, **params: {"results": [package]})
    monkeypatch.setattr(sources, "http_get", lambda url: downloaded.append(url) or Response())

    content, meta = sources.pull_sake()
    assert downloaded == ["https://bfs/q3.csv"]
    assert meta["resource_id"] == "q3"
    assert meta["published"] == "2026-11-18"
    assert meta["latest_period"] == "2013Q4"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda sake: sake.assign(rate=sake["rate"].where(sake.index != 3, 75.0)), "SAKE rates outside"),
        (lambda sake: sake.assign(rate=sake["rate"] / 100), "national rate outside"),  # a share instead of %
        (lambda sake: sake.assign(rate=sake["rate"].where(sake.index != 0, -1.0)), "SAKE rates outside"),
    ],
)
def test_validate_sources_stops_on_implausible_sake(sources, two_segments, change, message):
    sake, wea, lik, _ = sources
    with pytest.raises(SourceError, match=message):
        validate_sources(change(sake), wea, lik, RUN_DATE)


def test_validate_sources_stops_on_implausible_wea_and_inflation(sources, two_segments):
    sake, wea, lik, _ = sources
    with pytest.raises(SourceError, match="WEA values outside"):
        validate_sources(sake, wea.assign(value=wea["value"] * 100), lik, RUN_DATE)
    with pytest.raises(SourceError, match="inflation values since 2010 outside"):
        validate_sources(sake, wea, lik.assign(value=lik["value"] * 100), RUN_DATE)


def test_validate_sources_stops_on_future_periods(sources, two_segments):
    sake, wea, lik, _ = sources
    with pytest.raises(SourceError, match="lies after"):
        validate_sources(sake, wea, lik, "2014-01-15")  # files contain weeks and months after this date


def ckan_results(*packages):
    """A fake CKAN package_search that returns the given datasets for every query."""
    return lambda action, **params: {"results": list(packages)}


def test_find_sake_package_follows_a_recreated_dataset(monkeypatch):
    """A1: the BFS replaces the dataset on every release; the newest one with the same table number is found."""
    from src.feature_pipeline import sources

    table_url = "https://www.bfs.admin.ch/asset/de/ts-x-03.03.01.03a"
    old = {"id": "1", "name": "erwerbslosenquote-old", "url": table_url, "issued": "2026-08-18T06:30:00+00:00"}
    new = {"id": "2", "name": "erwerbslosenquote-new", "url": table_url, "issued": "2026-11-18T06:30:00+00:00"}
    other = {"id": "3", "name": "erwerbslose-rav", "url": "https://www.bfs.admin.ch/asset/de/ts-x-03.03.01.99",
             "issued": "2026-12-01T06:30:00+00:00"}
    monkeypatch.setattr(sources, "ckan", ckan_results(old, other, new))
    assert sources.find_sake_package()["name"] == "erwerbslosenquote-new"


def test_find_sake_package_matches_on_title_when_url_changes(monkeypatch):
    from src.feature_pipeline import config as cfg
    from src.feature_pipeline import sources

    renamed = {"id": "1", "name": "x", "url": "https://www.bfs.admin.ch/asset/de/36999999",
               "title": {"de": cfg.SAKE_TITLE_DE, "fr": "..."}, "issued": "2026-11-18"}
    monkeypatch.setattr(sources, "ckan", ckan_results(renamed))
    assert sources.find_sake_package()["name"] == "x"


def test_find_sake_package_fails_clearly_when_missing(monkeypatch):
    from src.feature_pipeline import sources

    monkeypatch.setattr(sources, "ckan", ckan_results({"id": "3", "name": "other", "url": "https://x/ts-x-01", "title": "Other"}))
    with pytest.raises(RuntimeError, match="no BFS dataset for table ts-x-03.03.01.03a"):
        sources.find_sake_package()
