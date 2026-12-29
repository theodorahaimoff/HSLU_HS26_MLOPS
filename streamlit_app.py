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
from src.inference_pipeline.monitor import DRIFT_Z, WARN_Z, official_rates

REPO_URL = "https://github.com/theodorahaimoff/HSLU_HS26_MLOPS"
STALE_AFTER_DAYS = 3
QUARTERS_SHOWN = 12

GENDER = {"Total": "All", "Frauen": "Women", "Männer": "Men"}
NATIONALITY = {"Total": "All", "Schweizer und Schweizerinnen": "Swiss", "Ausländer and Ausländerinnen": "Foreign"}
MONTHS = {"1": "January to March", "2": "April to June", "3": "July to September", "4": "October to December"}
SUDDEN_EVENTS = (
    "The estimates assume that the economy develops in a similar way as in past years. After a sudden shock, such as a pandemic, "
    "a war or a political crisis, they can be clearly wrong until its effects show up in the data."
)
INPUTS = {"z_wea_13w": "Economic activity", "z_lik_latest": "Inflation"}

RED, BLUE, DARK = "#c8374a", "#4f6d8f", "#1f2430"
PLAIN_AXIS = {"domain": False, "ticks": False, "labelFontSize": 13, "labelColor": "#4a5262"}

st.set_page_config(page_title="Swiss Unemployment Nowcast", page_icon="📊", layout="wide")
st.html(
    "<style>"
    ".stMainBlockContainer {max-width: 1520px; padding: 3.5rem clamp(1rem, 3vw, 3rem) 5rem;}"
    ".stTabs [role=tab] p {font-size: 1.05rem;}"
    ".st-key-question p {font-size: 1.6rem; font-weight: 600; line-height: 1.3;}"
    ".st-key-intro p {font-size: 1.08rem; line-height: 1.65;}"
    "</style>"
)


# --- Data and wording -------------------------------------------------------------------------------


@st.cache_data(ttl=600, show_spinner="Loading the latest estimates …")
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


def group_name(row: pd.Series) -> str:
    """Plain name of a group, e.g. "Foreign women aged 55 to 64"."""
    gender, nationality, age = row["gender"], row["nationality"], row["age_group"]
    if gender == nationality == age == "All":
        return "Everyone in Switzerland"
    if gender != "All":
        who = gender if nationality == "All" else f"{nationality} {gender.lower()}"
    elif nationality != "All":
        who = f"{nationality} nationals"
    else:
        who = "People"
    return who if age == "All" else f"{who} aged {age.replace('-', ' to ')}"


def national_row(newest: pd.DataFrame) -> pd.Series:
    return newest[(newest[["gender", "nationality", "age_group"]] == "All").all(axis=1)].iloc[0]


# --- Tab 1: one group -------------------------------------------------------------------------------


def choose_group(newest: pd.DataFrame) -> pd.Series:
    """The filter panel. All three choices together describe one group."""
    st.markdown("**Choose a group**")
    st.caption("The three choices work together and describe one group.")
    labels = {"gender": "Gender", "nationality": "Nationality", "age_group": "Age in years"}
    choice = {}
    for field, label in labels.items():
        options = ["All", *sorted(set(newest[field]) - {"All"})]
        choice[field] = st.pills(
            label,
            options,
            default="All",
            required=True,
            format_func=lambda option: option.replace("-", "–"),
        )
    return newest[(newest[list(choice)] == pd.Series(choice)).all(axis=1)].iloc[0]


def rate_chart(rates: pd.DataFrame, row: pd.Series) -> alt.LayerChart:
    """Official rates of the last three years, joined by a dashed line to the highlighted estimate."""
    official = rates[rates["segment"] == row["segment"]].tail(QUARTERS_SHOWN)[["quarter", "rate"]].assign(kind="Official rate")
    estimate = pd.DataFrame([{"quarter": row["target_quarter"], "rate": row["forecast"], "kind": "Estimate"}])
    bridge = pd.concat([official.tail(1), estimate])
    order = [quarter_label(q) for q in [*official["quarter"], row["target_quarter"]]]
    for table in (official, estimate, bridge):
        table["quarter"] = table["quarter"].map(quarter_label)
        table["label"] = table["rate"].map("{:.1f} %".format)

    error = 0 if pd.isna(row["typical_error"]) else row["typical_error"]
    estimate = estimate.assign(low=row["forecast"] - error, high=row["forecast"] + error)
    low, high = min(official["rate"].min(), estimate["low"].iloc[0]), max(official["rate"].max(), estimate["high"].iloc[0])
    margin = max(0.3, (high - low) * 0.2)
    scale = alt.Scale(domain=[max(0, low - margin), high + 2 * margin], nice=False, zero=False)  # room for the labels on top

    # Two-line labels: quarter above year
    axis = alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' ')", labelPadding=8, labelFlush=False, **PLAIN_AXIS)
    x = alt.X("quarter:N", sort=order, title=None, axis=axis)
    y = alt.Y(
        "rate:Q",
        title=None,
        scale=scale,
        axis=alt.Axis(labelExpr="datum.label + ' %'", tickCount=5, gridColor="#e7eaef", **PLAIN_AXIS),
    )
    tooltip = [
        alt.Tooltip("kind:N", title="Type"),
        alt.Tooltip("quarter:N", title="Quarter"),
        alt.Tooltip("rate:Q", title="Rate in %", format=".2f"),
    ]
    # The last official value is written on the side that the dashed line leaves free
    side = {"dx": 14, "dy": 18 if row["forecast"] >= row["latest_rate"] else -18, "fontWeight": "bold"}

    background = alt.Chart(estimate).mark_rect(color=RED, opacity=0.1).encode(x=x)
    line = alt.Chart(official).mark_line(color=BLUE, strokeWidth=2.5).encode(x=x, y=y)
    points = alt.Chart(official).mark_point(color=BLUE, filled=True, size=45, opacity=1).encode(x=x, y=y, tooltip=tooltip)
    last = alt.Chart(official.tail(1)).mark_text(color=BLUE, fontSize=13, **side).encode(x=x, y=y, text="label:N")
    dashes = alt.Chart(bridge).mark_line(color=RED, strokeWidth=2.5, strokeDash=[6, 5]).encode(x=x, y=y)
    spread = alt.Chart(estimate).mark_bar(color=RED, opacity=0.25, width=12, cornerRadius=6)
    spread = spread.encode(x=x, y=alt.Y("low:Q", scale=scale, title=None), y2="high:Q")
    dot = alt.Chart(estimate).mark_point(color=RED, filled=True, size=260, opacity=1).encode(x=x, y=y, tooltip=tooltip)
    header = {"color": RED, "baseline": "top", "fontWeight": "bold"}
    title = alt.Chart(estimate).mark_text(text="Estimate", fontSize=12, **header).encode(x=x, y=alt.value(8))
    number = alt.Chart(estimate).mark_text(fontSize=16, **header).encode(x=x, y=alt.value(24), text="label:N")
    layers = alt.layer(background, line, points, last, dashes, spread, dot, title, number)
    return layers.properties(height=420, padding={"right": 12}).configure_view(stroke=None, fill="#fafbfc")


def show_group(newest: pd.DataFrame, rates: pd.DataFrame) -> None:
    st.space("small")
    panel, result = st.columns([3, 8], gap="xlarge")
    with panel:
        with st.container(border=True):
            row = choose_group(newest)
        st.space("small")
        st.markdown("**Good to know**")
        st.caption(SUDDEN_EVENTS)

    national = national_row(newest)
    is_national = row["segment"] == national["segment"]
    name, quarter = group_name(row), quarter_label(row["target_quarter"])
    year_earlier = f"Q{row['target_quarter'][-1]} {int(row['target_quarter'][:4]) - 1}"
    with result:
        st.subheader(name, anchor=False)
        workforce = "the workforce" if is_national else "the workforce in this group"
        text = f"In {quarter}, an estimated **{row['forecast']:.1f} %** of {workforce} is unemployed"
        if not is_national:
            text += f", compared with {national['forecast']:.1f} % in all of Switzerland"
        st.markdown(text + ".")

        columns = st.columns(2 if is_national else 3)
        columns[0].metric(
            f"Estimate for {quarter}",
            f"{row['forecast']:.1f} %",
            f"{row['forecast'] - row['rate_year_earlier']:+.1f} points vs. {year_earlier}",
            delta_color="inverse",
        )
        columns[1].metric(f"Last official rate ({quarter_label(row['latest_quarter'])})", f"{row['latest_rate']:.1f} %")
        if not is_national:
            columns[2].metric(
                "Compared with the national rate",
                f"{row['forecast'] - national['forecast']:+.1f} points",
                help="Estimate for this group minus the estimate for everyone in Switzerland, in percentage points.",
            )
        if row["low_reliability"]:
            st.warning("Low reliability: the Federal Statistical Office flags the latest value of this group as uncertain.")

        st.space("small")
        st.altair_chart(rate_chart(rates, row), width="stretch")
        note = f"Unemployment rate of the selected group: {name[0].lower() + name[1:]}."
        if pd.notna(row["typical_error"]):
            note += (
                f" The light red bar shows the typical error: in past quarters, the estimate for this group was off by "
                f"{row['typical_error']:.1f} percentage points on average."
            )
        st.caption(note)


# --- Tab 2: all groups ------------------------------------------------------------------------------

COMPARISONS = {
    "Gender, nationality and age": {"gender", "nationality", "age_group"},
    "Age": {"age_group"},
    "Nationality": {"nationality"},
    "Gender": {"gender"},
}


def groups_split_by(newest: pd.DataFrame, fields: set[str]) -> pd.DataFrame:
    """Groups that are split by exactly these fields, so they do not overlap."""
    split = newest[["gender", "nationality", "age_group"]] != "All"
    return newest[(split == [field in fields for field in split.columns]).all(axis=1)]


def ranking_chart(groups: pd.DataFrame, national: float) -> alt.LayerChart:
    height = max(140, 34 * len(groups))
    y = alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, **PLAIN_AXIS))
    x = alt.X("forecast:Q", title=None, axis=None, scale=alt.Scale(domain=[0, groups["forecast"].max() * 1.15]))
    color = alt.condition(alt.datum.forecast > national, alt.value(RED), alt.value("#9db0c6"))
    tooltip = [
        alt.Tooltip("name:N", title="Group"),
        alt.Tooltip("forecast:Q", title="Estimate in %", format=".2f"),
        alt.Tooltip("latest_rate:Q", title="Last official rate in %", format=".2f"),
        alt.Tooltip("typical_error:Q", title="Typical error in points", format=".1f"),
    ]
    base = alt.Chart(groups)
    bars = base.mark_bar(cornerRadiusEnd=4, height=20).encode(x=x, y=y, color=color, tooltip=tooltip)
    numbers = base.mark_text(align="left", dx=6, fontSize=13, color=DARK).encode(x=x, y=y, text="label:N")
    average = pd.DataFrame({"forecast": [national]})
    line = alt.Chart(average).mark_rule(color=DARK, strokeDash=[5, 4], strokeWidth=1.5).encode(x="forecast:Q")
    return (bars + numbers + line).properties(height=height).configure_view(stroke=None)


def show_comparison(newest: pd.DataFrame) -> None:
    st.space("small")
    national = national_row(newest)["forecast"]
    available = [name for name, fields in COMPARISONS.items() if len(groups_split_by(newest, fields))]
    if available:
        by = st.segmented_control("Compare groups by", available, default=available[0], required=True)
        groups = groups_split_by(newest, COMPARISONS[by]).copy()
        groups["name"] = groups.apply(group_name, axis=1)
        groups["label"] = groups["forecast"].map("{:.1f} %".format) + groups["low_reliability"].map({True: " *", False: ""})
        top = groups.loc[groups["forecast"].idxmax()]
        st.markdown(
            f"**{top['name']}** have the highest estimated unemployment rate: **{top['forecast']:.1f} %**, "
            f"{top['forecast'] / national:.1f} times the national rate."
        )
        st.altair_chart(ranking_chart(groups, national), width="stretch")
        note = f"Red: above the national rate of {national:.1f} % (dashed line)."
        if groups["low_reliability"].any():
            note += " * Low reliability: the Federal Statistical Office flags the latest value of this group as uncertain."
        st.caption(note)

    with st.expander(f"Table with all {len(newest)} groups"):
        table = newest.assign(name=newest.apply(group_name, axis=1), change=newest["forecast"] - newest["rate_year_earlier"])
        columns = {
            "name": "Group",
            "forecast": st.column_config.NumberColumn("Estimate", format="%.1f %%"),
            "change": st.column_config.NumberColumn("Change from a year earlier", format="%+.1f points"),
            "latest_rate": st.column_config.NumberColumn("Last official rate", format="%.1f %%"),
            "typical_error": st.column_config.NumberColumn("Typical error", format="± %.1f points"),
            "low_reliability": st.column_config.CheckboxColumn("Low reliability"),
        }
        table = table.sort_values("forecast", ascending=False)
        st.dataframe(table[list(columns)], column_config=columns, hide_index=True, width="stretch")


# --- Tab 3: reliability -----------------------------------------------------------------------------


def input_state(z: float) -> str:
    if abs(z) <= WARN_Z:
        return "Normal"
    side = "high" if z > 0 else "low"
    return f"Unusually {side}" if abs(z) <= DRIFT_Z else f"Far too {side} for the model"


def drift_chart(latest: pd.Series) -> alt.LayerChart:
    """Where today's inputs lie compared with everything the model was trained on."""
    now = pd.DataFrame([{"input": name, "z": max(-4, min(4, latest[col]))} for col, name in INPUTS.items()])
    zones = pd.DataFrame(
        [
            {"input": name, "start": start, "end": end, "zone": zone}
            for name in INPUTS.values()
            for start, end, zone in [
                (-4, -DRIFT_Z, "Outside"),
                (-DRIFT_Z, -WARN_Z, "Unusual"),
                (-WARN_Z, WARN_Z, "Normal"),
                (WARN_Z, DRIFT_Z, "Unusual"),
                (DRIFT_Z, 4, "Outside"),
            ]
        ]
    )
    labels = "datum.value < 0 ? 'Much lower than usual' : datum.value > 0 ? 'Much higher than usual' : 'Average'"
    axis = alt.Axis(values=[-3, 0, 3], labelExpr=labels, title=None, grid=False, labelLimit=0, **PLAIN_AXIS)
    x = alt.X("start:Q", scale=alt.Scale(domain=[-4, 4]), axis=axis)
    y = alt.Y("input:N", title=None, sort=list(INPUTS.values()), axis=alt.Axis(**PLAIN_AXIS))
    color = alt.Color(
        "zone:N",
        title=None,
        scale=alt.Scale(domain=["Normal", "Unusual", "Outside"], range=["#cfe3d6", "#f6e3b5", "#f0c3c8"]),
        legend=alt.Legend(orient="top", labelFontSize=12),
    )
    bars = alt.Chart(zones).mark_bar(height=22).encode(x=x, x2="end:Q", y=y, color=color)
    today = alt.Chart(now).mark_point(filled=True, size=190, color=DARK, opacity=1)
    return (bars + today.encode(x="z:Q", y=y)).properties(height=alt.Step(40)).configure_view(stroke=None)


def show_reliability(newest: pd.DataFrame, monitoring: pd.DataFrame) -> None:
    st.space("small")
    first = newest.iloc[0]
    st.subheader("How the estimates are made", anchor=False)
    st.markdown(
        "The estimates combine the official unemployment rates of past quarters with two current indicators: the weekly index "
        "of economic activity and monthly inflation. A model learned from the quarters since 2011 how the "
        "rate of each group usually "
        "changes from one year to the next."
    )
    if newest["typical_error"].notna().any():
        st.markdown(
            f"**How close they are:** in a test on past quarters, the estimates were off by "
            f"**{newest['typical_error'].mean():.1f} percentage points** on average over all groups. Small groups are harder to "
            "estimate than large ones."
        )
    st.markdown(
        "**What they are not:** a forecast of future quarters. During a quarter, new data keeps the estimate up to date, but in "
        "tests it did not make it more accurate."
    )
    st.markdown(f"**When they can be wrong:** {SUDDEN_EVENTS[0].lower()}{SUDDEN_EVENTS[1:]}")

    if len(monitoring):
        latest = monitoring.sort_values("run").iloc[-1]
        st.subheader("Is the current situation something the model knows?", anchor=False)
        states = [f"{name}: **{input_state(latest[col]).lower()}**" for col, name in INPUTS.items()]
        st.markdown(
            "The model can only be trusted in situations similar to those it learned from. The dots show where today's "
            f"indicators lie compared with the years since 2011. {' · '.join(states)}."
        )
        st.altair_chart(drift_chart(latest), width="stretch")
        st.caption(
            f"Checked automatically after every update, last on {pd.to_datetime(latest['created_at']):%d.%m.%Y}. "
            f"If an indicator is in "
            "the red zone, a warning appears at the top of this page."
        )

    with st.expander("Technical details"):
        local = first["model_version"].startswith("local")
        st.markdown(
            f"- Model version: `{first['model_version']}` ({'trained locally' if local else 'champion in the W&B registry'})\n"
            f"- Data version: `{first['feature_version']}`, economic data as of {first['feature_time']}\n"
            f"- Estimates created: {first['created_at']:%d.%m.%Y %H:%M} UTC\n"
            f"- Code: [`{first['git_commit'][:7]}`]({REPO_URL}/commit/{first['git_commit']})"
        )
        if len(monitoring):
            checks = monitoring.sort_values("run", ascending=False).head(30)
            checks = checks.assign(date=pd.to_datetime(checks["created_at"], utc=True))
            st.markdown("**Drift checks**, distance from the training mean in standard deviations:")
            columns = {
                "date": st.column_config.DatetimeColumn("Checked (UTC)", format="DD.MM.YYYY HH:mm"),
                "status": "Status",
                **{col: st.column_config.NumberColumn(name, format="%+.2f") for col, name in INPUTS.items()},
            }
            st.dataframe(checks[list(columns)], column_config=columns, hide_index=True)


# --- Page -------------------------------------------------------------------------------------------


def main() -> None:
    history, rates, monitoring = load_data()
    st.title("Swiss Unemployment Nowcast", anchor=False)
    with st.container(key="question"):
        st.markdown(":primary[Who is most affected by unemployment in Switzerland?]")
    if history.empty:
        st.info("No estimates yet. Run the inference pipeline first.")
        st.stop()
    newest = history[history["run"] == history["run"].max()].copy()
    first = newest.iloc[0]
    quarter = first["target_quarter"]
    with st.container(key="intro", width=920):
        st.markdown(
            "Unemployment does not hit everyone equally: it depends on age, nationality and gender. Official figures show this "
            "only about seven weeks after a quarter has ended. This page **estimates the rates before they are published**, so "
            "that the most vulnerable groups become visible earlier."
        )
    st.caption(
        f"Current estimates: {quarter_label(quarter)} ({MONTHS[quarter[-1]]}) · updated {first['created_at']:%d.%m.%Y} · "
        f"model {first['model_version']}"
    )

    age = (datetime.now(UTC) - first["created_at"]).days
    if age >= STALE_AFTER_DAYS:
        st.warning(f"These estimates are {age} days old. The daily update has not run since then.")
    if len(monitoring) and monitoring.sort_values("run")["status"].iloc[-1] == "DRIFT":
        st.warning("Estimates are less reliable at the moment: the economic data is far outside what the model was trained on.")

    st.space("small")
    one, ranking, reliability = st.tabs(["Unemployment by group", "Most affected groups", "How reliable are the estimates?"])
    with one:
        show_group(newest, rates)
    with ranking:
        show_comparison(newest)
    with reliability:
        show_reliability(newest, monitoring)

    st.divider()
    st.caption(
        "Unemployment rate as defined by the International Labour Organization (ILO): share of the workforce without a job, "
        "looking for one and available. Each group is estimated on its own, so the groups may not add up to the national total. "
        "Sources: Federal Statistical Office (SAKE), SECO (weekly economic activity), SNB (inflation). HSLU "
        "student project, not an official "
        f"statistic. [Code and documentation]({REPO_URL})"
    )


main()
