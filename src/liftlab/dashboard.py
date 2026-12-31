"""Lift Lab dashboard. Run with `liftlab dashboard`."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from liftlab.decide import Verdict
from liftlab.klaviyo.client import Klaviyo, KlaviyoError, load_key
from liftlab.klaviyo.flow_builder import UNSUPPORTED
from liftlab.klaviyo.sync import SEED_FLOWS, count_groups, create_holdout_copy, list_flows
from liftlab.model import LiftModel
from liftlab.report import Report, klaviyo_report, simulated_report
from liftlab.simulate import DEMO_FLOWS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CAUSED, ATTRIBUTED = "#257de0", "#f47230"
BADGES = {
    Verdict.KEEP: ("✓", "Keep", "#0aac23"),
    Verdict.STOP: ("✕", "Stop", "#dc3c3d"),
    Verdict.KEEP_TESTING: ("…", "Keep testing", "#fbb315"),
    Verdict.NO_CLEAR_EFFECT: ("–", "No clear effect", "#9c9c9c"),
    Verdict.BROKEN_SPLIT: ("!", "Check the split", "#f18a59"),
}


@st.cache_resource(show_spinner="Preparing the model (first time only)...")
def get_model(n_flows: int) -> LiftModel:
    return LiftModel(n_flows)


@st.cache_data(show_spinner="Analyzing the store...")
def get_simulated(weeks: int, holdout: float, seed: int) -> Report:
    return simulated_report(
        get_model(len(DEMO_FLOWS)), weeks=weeks, holdout=holdout, seed=seed
    )


@st.cache_data(show_spinner="Reading from Klaviyo...", ttl=600)
def get_klaviyo() -> Report:
    return klaviyo_report(get_model(len(SEED_FLOWS)), get_client())


@st.cache_resource
def get_client() -> Klaviyo:
    return Klaviyo(load_key())


@st.cache_data(show_spinner="Reading your flows...", ttl=300)
def get_flows():
    client = get_client()
    flows = list_flows(client)
    keys = [f.holdout.flow_key for f in flows if f.holdout]
    return flows, count_groups(client, keys)


def usd(x: float) -> str:
    return f"-${-x:,.0f}" if round(x) < 0 else f"${abs(x):,.0f}"


def main() -> None:
    st.set_page_config(page_title="Lift Lab", page_icon="🧪", layout="wide")
    st.title("Lift Lab")
    st.markdown("**Which Klaviyo flows really make you money?**")
    results, setup, method = st.tabs(["Results", "Test a flow", "How it works"])
    with results:
        show_results()
    with setup:
        show_setup()
    with method:
        st.markdown(HOW_IT_WORKS)


def show_results() -> None:
    source_column, *controls = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    source = source_column.radio(
        "Data", ["Simulated store", "Klaviyo test account"], horizontal=True, key="source"
    )
    if source == "Simulated store":
        weeks = controls[0].select_slider("Weeks of data", [4, 8, 12, 26, 52], value=12)
        holdout = controls[1].select_slider(
            "Shoppers held out", [10, 20, 30, 40, 50], value=30, format_func=lambda x: f"{x}%"
        )
        reveal = controls[2].toggle("Reveal the true answer", key="reveal")
        report = get_simulated(weeks, holdout / 100, seed=0)
        st.caption(
            "Simulated shoppers. We chose each flow's true effect, so the estimates can be checked."
        )
    else:
        reveal = False
        try:
            report = get_klaviyo()
        except (KlaviyoError, ValueError) as error:
            st.error(f"Couldn't read from Klaviyo. {error}")
            st.info("Add your key to `.env`, then run `liftlab seed`. Older events load slowly.")
            return
        st.caption(
            "Synthetic shoppers stored in Klaviyo and read back through its API. This sample is "
            "small, so the ranges are wide. Nothing was sent, so there are no attributed sales."
        )
    show_headline(report)
    st.plotly_chart(
        effect_chart(report.table, reveal), width="stretch", theme=None,
        config={"displayModeBar": False},
    )
    show_verdicts(report.table)
    with st.expander("See the numbers as a table"):
        st.dataframe(number_table(report.table, reveal), width="stretch")


def show_headline(report: Report) -> None:
    low, middle, high = report.total
    columns = st.columns(3)
    if "attributed" in report.table:
        columns[0].metric("Sales attribution claims", usd(report.table["attributed"].sum()))
    else:
        columns[0].metric("Shoppers in tests", f"{report.shoppers:,}")
    columns[1].metric("Sales these flows really caused", usd(middle))
    columns[1].caption(f"Likely between {usd(low)} and {usd(high)}")
    columns[2].metric("Cost of testing", f"{usd(report.holdout_cost_per_week)} per week")
    columns[2].caption("Estimated sales given up by holding shoppers out")


def effect_chart(table: pd.DataFrame, reveal: bool) -> go.Figure:
    rows = table.iloc[::-1]
    figure = go.Figure()
    figure.add_scatter(
        x=rows["caused"], y=rows.index, mode="markers", name="Really caused (80% range)",
        marker={"color": CAUSED, "size": 12, "line": {"color": "white", "width": 2}},
        error_x={
            "type": "data", "symmetric": False, "array": rows["high"] - rows["caused"],
            "arrayminus": rows["caused"] - rows["low"], "color": CAUSED, "thickness": 2, "width": 0,
        },
        customdata=[[usd(r.caused), usd(r.low), usd(r.high)] for r in rows.itertuples()],
        hovertemplate="<b>%{y}</b><br>Caused %{customdata[0]}"
        "<br>Likely %{customdata[1]} to %{customdata[2]}<extra></extra>",
    )
    if "attributed" in rows:
        figure.add_scatter(
            x=rows["attributed"], y=rows.index, mode="markers", name="Attribution claims",
            marker={"color": ATTRIBUTED, "size": 12, "symbol": "square",
                    "line": {"color": "white", "width": 2}},
            customdata=[usd(x) for x in rows["attributed"]],
            hovertemplate="<b>%{y}</b><br>Attribution claims %{customdata}<extra></extra>",
        )
    if reveal:
        figure.add_scatter(
            x=rows["truth"], y=rows.index, mode="markers", name="True answer",
            marker={"color": INK, "size": 13, "symbol": "diamond-open", "line": {"width": 2}},
            customdata=[usd(x) for x in rows["truth"]],
            hovertemplate="<b>%{y}</b><br>True answer %{customdata}<extra></extra>",
        )
    figure.add_vline(x=0, line={"color": MUTED, "width": 1})
    figure.update_layout(
        title={"text": "Sales from shoppers who got each flow", "font": {"size": 16}, "x": 0},
        height=110 + 52 * len(rows), margin={"l": 0, "r": 20, "t": 80, "b": 30},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        font={"color": INK, "size": 14}, plot_bgcolor="white", paper_bgcolor="white",
        xaxis={"tickformat": "$,.0f", "gridcolor": GRID, "zeroline": False},
        yaxis={"showgrid": False, "automargin": True, "ticksuffix": "  "},
    )
    return figure


def show_verdicts(table: pd.DataFrame) -> None:
    st.subheader("What to do")
    order = list(BADGES)
    ranked = table.assign(rank=table["verdict"].map(order.index)).sort_values("rank", kind="stable")
    for flow, row in ranked.iterrows():
        icon, label, color = BADGES[row["verdict"]]
        name, badge, advice = st.columns([2, 2, 6])
        name.markdown(f"**{flow}**")
        badge.html(
            f'<span style="display:inline-block;width:20px;height:20px;border-radius:10px;'
            f"background:{color};color:{INK};text-align:center;line-height:20px;font-weight:700;"
            f'margin-right:8px">{icon}</span>{html.escape(label)}'
        )
        advice.write(row["advice"])


def number_table(table: pd.DataFrame, reveal: bool) -> pd.DataFrame:
    names = {"attributed": "Attribution claims", "caused": "Really caused", "low": "Low end",
             "high": "High end"}
    if reveal:
        names["truth"] = "True answer"
    shown = table[[c for c in names if c in table]].rename(columns=names).map(usd)
    shown["Verdict"] = [BADGES[v][1] for v in table["verdict"]]
    return shown.rename_axis("Flow")


def show_setup() -> None:
    try:
        flows, groups = get_flows()
    except KlaviyoError as error:
        st.error(f"Couldn't connect to Klaviyo. {error}")
        return
    st.subheader("Start a test")
    ready = [f for f in flows if not f.holdout and f.definition.get("actions")]
    if not ready:
        st.info("No flows to test yet. Build a flow with at least one step in Klaviyo first.")
    else:
        show_create(ready)
    st.subheader("Your tests")
    if st.button("Refresh"):
        get_flows.clear()
        st.rerun()
    tests = [f for f in flows if f.holdout]
    if not tests:
        st.write("None yet.")
        return
    st.dataframe(
        pd.DataFrame(
            {
                "Test": [f.name for f in tests],
                "Status": [f.status.capitalize() for f in tests],
                "Held out (goal)": [f"{f.holdout.percent}%" for f in tests],
                "Got the flow": [int(groups.loc[f.holdout.flow_key, "treatment"]) for f in tests],
                "Held out": [int(groups.loc[f.holdout.flow_key, "control"]) for f in tests],
                "Open": [f"https://www.klaviyo.com/flow/{f.id}/edit" for f in tests],
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={"Open": st.column_config.LinkColumn(display_text="Open in Klaviyo")},
    )


def show_create(ready: list) -> None:
    left, right = st.columns(2)
    flow = left.selectbox("Flow", ready, format_func=lambda f: f"{f.name} ({f.status})")
    percent = right.slider("Shoppers to hold out", 10, 50, 30, step=5, format="%d%%")
    blocked = {a["type"] for a in flow.definition["actions"]} & UNSUPPORTED
    if blocked:
        st.warning(f"This flow can't be tested yet. It uses: {', '.join(sorted(blocked))}.")
    st.write(
        f"Lift Lab will create a **draft copy** of this flow that randomly holds out {percent}% of "
        "shoppers. Your original stays as it is, and nothing is sent."
    )
    if st.button("Create draft test", type="primary", disabled=bool(blocked)):
        try:
            flow_id = create_holdout_copy(get_client(), flow, percent)
        except (KlaviyoError, ValueError) as error:
            st.error(f"Klaviyo didn't create the test. {error}")
            return
        get_flows.clear()
        st.success("Draft created. Press Refresh to see it in your tests.")
        st.link_button("Review it in Klaviyo", f"https://www.klaviyo.com/flow/{flow_id}/edit")
        st.warning(
            "When you turn the test on, turn the original flow off. Otherwise shoppers get both."
        )


HOW_IT_WORKS = """
**1. Klaviyo flips a coin.** When a shopper enters a tested flow, Klaviyo randomly decides whether
they get it. Their group is saved on their profile, so it never changes.

**2. We compare everyone in both groups.** Not only people who opened or clicked, because keen
shoppers do that more and would often buy anyway.

**3. A model handles small numbers.** Flows with little data borrow strength from your other flows.
How many people buy and how much they spend are estimated separately, because a coupon can raise one
and shrink the other.

**4. You get a verdict only when it's earned.** *Keep* or *Stop* needs at least 90% certainty about
the direction. The lines on the chart are 80% ranges: when a line doesn't touch zero, that bar is
met.

**What to watch out for**
- Holding shoppers out can cost sales, so that cost is shown.
- Checking often and stopping at the first good result can mislead. Pick a length and stick to it.
"""


main()
