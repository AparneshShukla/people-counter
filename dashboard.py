"""Results dashboard. Start with: streamlit run dashboard.py"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).parent / "results"
PERIODS = {"10 seconds": 10, "1 minute": 60, "1 hour": 3600}

st.set_page_config(page_title="People counter", layout="wide")
st.title("People counter")

runs = sorted(p.parent.name for p in RESULTS.glob("*/summary.json"))
if not runs:
    st.info("No results yet. Run count.py on a video first.")
    st.stop()

chosen = RESULTS / st.selectbox("Video", runs, key="video")
summary = json.loads((chosen / "summary.json").read_text(encoding="utf-8"))
events = pd.read_csv(chosen / "events.csv")

for column, (label, value) in zip(st.columns(4), {
    "In": summary["in"],
    "Out": summary["out"],
    "Net change": f"{summary['in'] - summary['out']:+d}",
    "Video length": f"{summary['video_seconds']:.0f} s",
}.items()):
    column.metric(label, value)

left, right = st.columns(2)
with left:
    st.subheader("Annotated video")
    st.video(str(chosen / "annotated.webm"))
with right:
    st.subheader("Busy areas")
    st.image(str(chosen / "heatmap.png"))

st.subheader("Crossings over time")
default = 0 if summary["video_seconds"] < 300 else 1 if summary["video_seconds"] < 7200 else 2
period = PERIODS[st.radio("Group by", PERIODS, index=default, horizontal=True)]
starts = range(0, int(summary["video_seconds"]) + 1, period)
table = (
    events.assign(start=(events["time_s"] // period * period).astype(int))
    .groupby(["start", "direction"]).size().unstack(fill_value=0)
    .reindex(index=starts, columns=["in", "out"], fill_value=0)
    .rename_axis("start").reset_index()
    .melt("start", var_name="direction", value_name="people")
)
table["time"] = table["start"].map(lambda s: f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}")
st.altair_chart(
    alt.Chart(table).mark_bar().encode(
        x=alt.X("time:O", title="Time in video"),
        xOffset="direction:N",
        y=alt.Y("people:Q", title="People", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("direction:N", title=None,
                        scale=alt.Scale(domain=["in", "out"], range=["#2f9e58", "#e8743b"])),
        tooltip=["time", "direction", "people"],
    ).properties(height=280)
)

st.subheader("Event log")
st.dataframe(events, hide_index=True)
st.download_button("Download CSV", (chosen / "events.csv").read_bytes(), f"{chosen.name}.csv", "text/csv")
