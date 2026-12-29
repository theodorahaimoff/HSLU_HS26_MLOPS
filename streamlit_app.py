"""Streamlit app (MS4): shows the stored forecasts of the inference pipeline. It computes no prediction itself (D13).

    uv run --group ui streamlit run streamlit_app.py    # GCS if GCS_BUCKET is set, otherwise the files under data/
"""

from datetime import UTC, datetime

import altair as alt
import pandas as pd
import streamlit as st

from src.common.feature_store import load_features
from src.common.forecast_store import load_forecast_history, load_monitoring_history
from src.common.storage import get_store
from src.inference_pipeline.monitor import official_rates

REPO_URL = "https://github.com/theodorahaimoff/HSLU_HS26_MLOPS"
STALE_AFTER_DAYS = 3

GENDER = {"Total": "All", "Frauen": "Women", "Männer": "Men"}
NATIONALITY = {"Total": "All", "Schweizer und Schweizerinnen": "Swiss", "Ausländer and Ausländerinnen": "Foreign"}

st.set_page_config(page_title="Swiss Unemployment Nowcast", page_icon="📊", layout="wide")


@st.cache_data(ttl=600, show_spinner="Loading the latest forecasts …")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read again after 10 minutes at most, so a new inference run appears without a new deployment."""
    store = get_store()
    history = load_forecast_history(store)
    if history.empty:
        return history, pd.DataFrame(), pd.DataFrame()
    history["gender"] = history["gender"].replace(GENDER)
    history["nationality"] = history["nationality"].replace(NATIONALITY)
    history["age_group"] = history["age_group"].replace({"Total": "All"}).str.replace(" Jahre", "")
    history["created_at"] = pd.to_datetime(history["created_at"], utc=True)
    return history, official_rates(load_features(store)), load_monitoring_history(store)


def quarter_label(quarter: str) -> str:
    return f"Q{quarter[-1]} {quarter[:4]}"


def rate_chart(rates: pd.DataFrame, row: pd.Series) -> alt.LayerChart:
    """Official rates of the last five years and the estimate, with its typical error."""
    official = rates[rates["segment"] == row["segment"]].tail(20)
    points = pd.concat(
        [
            official.assign(kind="Official rate (SAKE)")[["quarter", "rate", "kind"]],
            pd.DataFrame([{"quarter": row["target_quarter"], "rate": row["forecast"], "kind": "Estimate"}]),
        ]
    )
    points["quarter"] = points["quarter"].map(quarter_label)
    x = alt.X("quarter:N", sort=points["quarter"].tolist(), title=None, axis=alt.Axis(labelAngle=-45))
    y = alt.Y("rate:Q", title="Unemployment rate in %", scale=alt.Scale(zero=False))
    color = alt.Color(
        "kind:N",
        title=None,
        scale=alt.Scale(domain=["Official rate (SAKE)", "Estimate"], range=["#5b7a99", "#d1495b"]),
        legend=alt.Legend(orient="top"),
    )
    tooltip = [alt.Tooltip("quarter:N", title="Quarter"), alt.Tooltip("rate:Q", title="Rate in %", format=".2f")]
    base = alt.Chart(points)
    line = base.transform_filter(alt.datum.kind != "Estimate").mark_line(point=True)
    dot = base.transform_filter(alt.datum.kind == "Estimate").mark_point(size=140, filled=True)
    layers = [mark.encode(x=x, y=y, color=color, tooltip=tooltip) for mark in (line, dot)]
    if pd.notna(row["typical_error"]):
        band = pd.DataFrame(
            {
                "quarter": [quarter_label(row["target_quarter"])],
                "low": [row["forecast"] - row["typical_error"]],
                "high": [row["forecast"] + row["typical_error"]],
            }
        )
        error = alt.Chart(band).mark_rule(color="#d1495b", strokeWidth=2)
        layers.append(error.encode(x=alt.X("quarter:N", sort=points["quarter"].tolist()), y="low:Q", y2="high:Q"))
    return alt.layer(*layers).properties(height=360)


def show_segment(newest: pd.DataFrame, history: pd.DataFrame, rates: pd.DataFrame) -> None:
    columns = st.columns(3)
    choice = {}
    labels = {"gender": "Gender", "nationality": "Nationality", "age_group": "Age group"}
    for column, (field, label) in zip(columns, labels.items(), strict=True):
        options = ["All", *sorted(set(newest[field]) - {"All"})]
        choice[field] = column.segmented_control(label, options, default="All", required=True)
    row = newest[(newest[list(choice)] == pd.Series(choice)).all(axis=1)].iloc[0]

    quarter, year_earlier = quarter_label(row["target_quarter"]), int(row["target_quarter"][:4]) - 1
    left, middle, right = st.columns(3)
    left.metric(
        f"Estimate for {quarter}",
        f"{row['forecast']:.1f} %",
        f"{row['forecast'] - row['rate_year_earlier']:+.1f} pp vs. Q{quarter[1]} {year_earlier}",
        delta_color="inverse",
    )
    middle.metric(f"Latest official rate, {quarter_label(row['latest_quarter'])}", f"{row['latest_rate']:.1f} %")
    if pd.notna(row["typical_error"]):
        right.metric("Typical error", f"± {row['typical_error']:.1f} pp", help="Mean absolute error in the backtest.")
    if row["low_reliability"]:
        st.warning("Low reliability: the BFS flags the latest value of this group as uncertain.")

    st.altair_chart(rate_chart(rates, row), width="stretch")

    path = history[(history["segment"] == row["segment"]) & (history["target_quarter"] == row["target_quarter"])]
    if path["run"].nunique() > 1:
        with st.expander(f"How the estimate for {quarter} has moved"):
            chart = alt.Chart(path).mark_line(point=True, color="#d1495b")
            chart = chart.encode(
                x=alt.X("created_at:T", title="Forecast run"),
                y=alt.Y("forecast:Q", title="Estimate in %", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("created_at:T", title="Run", format="%d.%m.%Y %H:%M"),
                    alt.Tooltip("forecast:Q", title="Estimate in %", format=".2f"),
                    alt.Tooltip("model_version:N", title="Model"),
                ],
            )
            st.altair_chart(chart.properties(height=240), width="stretch")
            st.caption("The estimate follows new data, but in the backtest it did not get more accurate during a quarter.")


def show_all_segments(newest: pd.DataFrame) -> None:
    table = newest.assign(change=newest["forecast"] - newest["rate_year_earlier"])
    columns = {
        "gender": "Gender",
        "nationality": "Nationality",
        "age_group": "Age group",
        "forecast": st.column_config.NumberColumn("Estimate", format="%.1f %%"),
        "change": st.column_config.NumberColumn("vs. a year earlier", format="%+.1f pp"),
        "latest_rate": st.column_config.NumberColumn("Latest official", format="%.1f %%"),
        "typical_error": st.column_config.NumberColumn("Typical error", format="± %.1f pp"),
        "low_reliability": st.column_config.CheckboxColumn("Low reliability"),
    }
    st.dataframe(table[list(columns)], column_config=columns, hide_index=True, width="stretch", height=600)


def show_system(newest: pd.DataFrame, monitoring: pd.DataFrame) -> None:
    first = newest.iloc[0]
    source = "trained locally" if first["model_version"].startswith("local") else "champion in the W&B registry"
    st.markdown(
        f"""
| | |
|---|---|
| Model version | `{first["model_version"]}` ({source}) |
| Economic data as of | {first["feature_time"]} |
| Feature version | `{first["feature_version"]}` |
| Forecast created | {first["created_at"]:%d.%m.%Y %H:%M} UTC |
| Code | [`{first["git_commit"][:7]}`]({REPO_URL}/commit/{first["git_commit"]}) |
"""
    )
    if monitoring.empty:
        st.info("No monitoring report yet.")
        return
    latest = monitoring.sort_values("run").iloc[-1]
    st.subheader("Input drift")
    st.markdown(f"Status: **{latest['status']}**, checked {pd.to_datetime(latest['created_at']):%d.%m.%Y %H:%M} UTC")
    z = monitoring.assign(created_at=pd.to_datetime(monitoring["created_at"], utc=True)).melt(
        id_vars="created_at", value_vars=["z_wea_13w", "z_lik_latest"], var_name="input", value_name="z"
    )
    z["input"] = z["input"].map({"z_wea_13w": "Economic activity (WEA)", "z_lik_latest": "Inflation"})
    lines = alt.Chart(z).mark_line(point=True)
    lines = lines.encode(
        x=alt.X("created_at:T", title=None),
        y=alt.Y("z:Q", title="Standard deviations from the training mean", scale=alt.Scale(domain=[-4, 4], clamp=True)),
        color=alt.Color("input:N", title=None, legend=alt.Legend(orient="top")),
        tooltip=["input:N", alt.Tooltip("created_at:T", format="%d.%m.%Y %H:%M"), alt.Tooltip("z:Q", format="+.2f")],
    )
    limits = alt.Chart(pd.DataFrame({"z": [-3, 3]})).mark_rule(strokeDash=[4, 4], color="#d1495b").encode(y="z:Q")
    st.altair_chart((lines + limits).properties(height=280), width="stretch")
    st.caption("Beyond ±3 (dashed), the inputs are far from anything the model was trained on.")


def main() -> None:
    history, rates, monitoring = load_data()
    st.title("Swiss Unemployment Nowcast")
    if history.empty:
        st.info("No forecasts yet. Run the inference pipeline first.")
        st.stop()
    newest = history[history["run"] == history["run"].max()].copy()
    first = newest.iloc[0]
    st.markdown(
        f"An estimate of the unemployment rate in **{quarter_label(first['target_quarter'])}**, which is not published yet. "
        "It is not an outlook on a later quarter."
    )
    st.caption(
        f"Economic data as of {first['feature_time']} · model {first['model_version']} · "
        f"created {first['created_at']:%d.%m.%Y %H:%M} UTC"
    )

    age = (datetime.now(UTC) - first["created_at"]).days
    if age >= STALE_AFTER_DAYS:
        st.warning(f"These estimates are {age} days old. The daily update has not run since then.")
    if len(monitoring) and monitoring.sort_values("run")["status"].iloc[-1] == "DRIFT":
        st.warning("Estimates are less reliable at the moment: the economic data is far outside what the model was trained on.")

    segment, everything, system = st.tabs(["Explore a group", "All 45 groups", "Model and monitoring"])
    with segment:
        show_segment(newest, history, rates)
    with everything:
        show_all_segments(newest)
    with system:
        show_system(newest, monitoring)

    st.divider()
    st.caption(
        "Unemployment rate as defined by the ILO. Each group is estimated on its own, so the groups may not add up to the "
        "national total. Sources: BFS (SAKE), SECO (WEA), SNB/BFS (inflation). "
        f"HSLU student project, not an official statistic. [Code and documentation]({REPO_URL})"
    )


main()
