"""Public online demo. Shows only the fictional sample report.

It has no research form and never loads API keys, so visitors cannot spend credits.
Try it locally:  .venv\\Scripts\\streamlit.exe run online_demo/demo_app.py
"""

import sys
from pathlib import Path

import streamlit as st

# This file is in a subfolder, so tell Python where the project's own modules are.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dashboard import data  # noqa: E402
from dashboard.page import show_report  # noqa: E402

CODE_URL = "https://github.com/ashokradhika/marketlens-ai"

st.set_page_config(page_title="MarketLens AI demo", page_icon=":material/query_stats:", layout="wide")

with st.sidebar:
    st.title("MarketLens AI", anchor=False)
    st.markdown(
        "A team of AI agents that finds a company's competitors, researches them on the web, "
        "checks the evidence and writes a cited strategy report."
    )
    st.markdown(
        "**This is a demo.** It shows a sample report about made-up brands. "
        "Live research runs only in the full version."
    )
    st.link_button("View the code on GitHub", CODE_URL, icon=":material/code:", width="stretch")

report = data.load_report(data.DEMO_FILE)
if report:
    show_report(report)
else:
    st.error("The sample report is missing or damaged.")
