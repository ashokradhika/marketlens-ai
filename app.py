"""MarketLens AI dashboard.

Run:  .venv\\Scripts\\streamlit.exe run app.py

Opening the page and viewing reports is free. Only "Run research" uses credits.
"""

from pathlib import Path

import streamlit as st

from config.settings import ConfigurationError, Settings, load_settings
from dashboard import data, sections
from dashboard.data import safe
from dashboard.runner import ResearchRun, RunManager
from models.schemas import AgentStatus, FinalReport, ResearchRequest, SearchProviderName
from services import report_service
from services.report_service import to_markdown

SUGGESTED_MODELS = ["anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.6"]
PROVIDER_NAMES = {
    SearchProviderName.TAVILY: "Tavily",
    SearchProviderName.EXA: "Exa",
    SearchProviderName.CONTEXT_DEV: "Context.dev",
}


@st.cache_resource
def run_manager() -> RunManager:
    """Shared by all page loads, so refreshing the browser does not lose a run."""
    return RunManager()


@st.cache_data(max_entries=20)
def read_report(path: Path, modified: float) -> FinalReport | None:
    """`modified` makes Streamlit read the file again if it changes."""
    return data.load_report(path)


def research_form(settings: Settings | None, problem: str | None) -> None:
    """Sidebar form. Nothing is sent until the button is pressed."""
    st.header("New live research")
    defaults = ResearchRequest()
    busy = bool(run_manager().current and run_manager().current.active)
    available = settings.configured_search_providers() if settings else []
    model = settings.openrouter_model if settings else None
    models = list(dict.fromkeys([m for m in [model, *SUGGESTED_MODELS] if m]))

    with st.form("research", border=False):
        company = st.text_input("Company", defaults.company)
        category = st.text_input("Product category", defaults.category)
        geography = st.text_input("Market", defaults.geography)
        count = st.slider("Number of competitors", 1, 5, defaults.competitor_count)
        days = st.selectbox(
            "News timeframe", [30, 90, 180, 365], index=1, format_func=lambda d: f"Last {d} days"
        )
        providers = st.multiselect(
            "Search providers",
            available,
            default=available,
            format_func=PROVIDER_NAMES.get,
            help="Providers with a key in your .env file. Add a key there to see more.",
        )
        chosen_model = st.selectbox(
            "AI model",
            models,
            accept_new_options=True,
            help="Any OpenRouter model ID with structured output. Prices differ a lot.",
        )
        sentiment = st.checkbox(
            "Include customer reviews",
            defaults.customer_sentiment,
            help="Adds two searches per brand.",
        )
        submitted = st.form_submit_button(
            "Run research",
            type="primary",
            icon=":material/search:",
            width="stretch",
            disabled=busy or problem is not None,
        )
    if problem:
        st.error(safe(problem))
        return
    st.caption(f"Uses paid API credits. Stops at {settings.max_search_calls} searches.")
    if not submitted:
        return
    if not (company.strip() and category.strip() and geography.strip()):
        st.error("Fill in the company, product category and market.")
    elif not providers:
        st.error("Choose at least one search provider.")
    else:
        request = ResearchRequest(
            company=company,
            category=category,
            geography=geography,
            competitor_count=count,
            news_days=days,
            customer_sentiment=sentiment,
        )
        run_manager().start(ResearchRun(request, settings, chosen_model, providers))
        st.rerun()


def check_settings() -> tuple[Settings | None, str | None]:
    """Return the settings, and what the user has to fix before a live run."""
    try:
        settings = load_settings()
    except ConfigurationError as error:
        return None, str(error)
    try:
        settings.require_llm()
        settings.require_search()
    except ConfigurationError as error:
        return settings, str(error)
    return settings, None


def choose_report() -> FinalReport | None:
    """Pick the demo or a saved report. A run that just finished is selected once."""
    run = run_manager().current
    if run and run.saved_as and st.session_state.get("shown_run") != run.saved_as.name:
        st.session_state["shown_run"] = run.saved_as.name
        st.session_state["report_file"] = run.saved_as

    files = [*data.saved_reports(report_service.REPORTS_DIR), data.DEMO_FILE]
    if st.session_state.get("report_file") not in files:
        st.session_state["report_file"] = files[0]
    path = st.selectbox("Report to view", files, format_func=report_name, key="report_file")
    return read_report(path, path.stat().st_mtime) if path.exists() else None


def report_name(path: Path) -> str:
    if path == data.DEMO_FILE:
        return "Demo (fictional data)"
    report = read_report(path, path.stat().st_mtime)
    if report is None:
        return f"{path.name} (cannot be read)"
    return f"{report.request.company}, {report.generated_at:%Y-%m-%d %H:%M}"


@st.fragment(run_every=2)
def live_progress(run: ResearchRun) -> None:
    """Refreshes itself every two seconds without redrawing the rest of the page."""
    if not run.active:
        st.rerun()  # finished: redraw the whole page with the new report
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**:primary-badge[LIVE] Researching {safe(run.request.company)}**")
            st.button(
                "Stopping after this step" if run.stopping else "Stop",
                on_click=run.request_stop,
                disabled=run.stopping,
                help="Stops when the current step ends. No report is saved.",
            )
        st.caption(
            f"{run_seconds(run)} · {run.search_calls} of at most "
            f"{run.settings.max_search_calls} searches used"
        )
        if not run.steps:
            st.markdown(":material/hourglass_top: Connecting")
        progress_lines(run)


def run_seconds(run: ResearchRun) -> str:
    seconds = int(max((s.started + s.elapsed for s in run.steps.values()), default=run.started)
                  - run.started)  # fmt: skip
    return f"{seconds // 60} min {seconds % 60} s"


def progress_lines(run: ResearchRun) -> None:
    lines = []
    for step in list(run.steps.values()):
        icon, state = (
            (":material/progress_activity:", "running")
            if step.seconds is None
            else (":material/error:", "failed")
            if step.failed
            else (":material/check_circle:", "finished")
        )
        brand = f", {safe(step.brand)}" if step.brand else ""
        lines.append(f"{icon} {step.name}{brand}: {state}, {step.elapsed:.0f} s")
    st.markdown("  \n".join(lines))
    failed = [e for e in list(run.events) if e.status == AgentStatus.FAILED]
    for event in failed:
        brand = f" ({safe(event.brand)})" if event.brand else ""
        st.warning(f"{safe(event.agent)}{brand}: {safe(event.message or 'failed')}")


def show_run() -> None:
    run = run_manager().current
    if run is None:
        return
    if run.active:
        live_progress(run)
    elif run.error:
        st.error(f"**Research did not finish.** {safe(run.error)}")
    elif run.stopped:
        st.warning("You stopped the last run, so it has no report.")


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


st.set_page_config(page_title="MarketLens AI", page_icon=":material/query_stats:", layout="wide")

with st.sidebar:
    st.title("MarketLens AI", anchor=False)
    current_report = choose_report()
    research_form(*check_settings())

show_run()
if current_report:
    show_report(current_report)
else:
    st.error("This report file is missing or damaged. Choose another one in the sidebar.")
