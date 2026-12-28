"""One whole report: title, downloads, summary and tabs.

Used by both the full dashboard (app.py) and the online demo.
"""

import streamlit as st

from dashboard import sections
from dashboard.data import safe
from models.schemas import FinalReport
from services.report_service import to_markdown


def show_report(report: FinalReport) -> None:
    demo = report.mode == "demo"
    if demo:
        st.warning(
            "**Demo data.** Every brand, product, price and link below is fictional.",
            icon=":material/science:",
        )
    request = report.request
    with st.container(horizontal=True, vertical_alignment="bottom"):
        with st.container():
            st.title(safe(request.company), anchor=False)
            badge = ":orange-badge[DEMO]" if demo else ":green-badge[LIVE RESEARCH]"
            st.markdown(f"{badge} {safe(request.category)} · {safe(request.geography)} · "
                        f"{report.generated_at:%Y-%m-%d %H:%M} UTC")  # fmt: skip
        name = f"{'DEMO-' if demo else ''}{report.generated_at:%Y%m%d-%H%M%S}"
        st.download_button(
            "Markdown",
            to_markdown(report),
            f"{name}.md",
            "text/markdown",
            on_click="ignore",
            icon=":material/download:",
            help="Download the report as Markdown",
        )
        st.download_button(
            "JSON",
            report.model_dump_json(indent=2),
            f"{name}.json",
            "application/json",
            on_click="ignore",
            icon=":material/download:",
            help="Download all the data as JSON",
        )
    if report.errors:
        st.warning(
            f"This report may be incomplete: {len(report.errors)} problems happened during "
            "research. See Agent activity."
        )
    sections.summary(report)

    tabs = {
        "Overview": sections.overview,
        "Products": sections.products,
        "Pricing": sections.pricing,
        "Features": sections.features,
        "News": sections.news,
        "Customers": sections.customers,
        "Strategy": sections.strategy,
        "Agent activity": sections.activity,
        "Sources": sections.evidence,
        "Quality": sections.quality,
        "History": sections.history,
    }
    for tab, draw in zip(st.tabs(list(tabs)), tabs.values(), strict=True):
        with tab:
            draw(report)
