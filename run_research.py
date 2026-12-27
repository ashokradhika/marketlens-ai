"""Runs live research in the terminal. Uses real, paid API calls.

Run:   .venv\\Scripts\\python.exe run_research.py
Help:  .venv\\Scripts\\python.exe run_research.py --help
"""

import argparse
import logging
import sys
import time

import httpx
from pydantic import ValidationError

from config.settings import ConfigurationError, load_settings
from models.schemas import ResearchRequest, SearchProviderName
from services.llm_service import (
    UsageCounter,
    check_model_supports_structured_output,
    create_llm,
)
from services.report_service import save_report, to_markdown
from tools.search_provider import create_search_service
from workflows.research_graph import build_graph
from workflows.state import new_state


def parse_arguments(
    arguments: list[str] | None = None,
) -> tuple[ResearchRequest, list[SearchProviderName] | None]:
    defaults = ResearchRequest()
    parser = argparse.ArgumentParser(description="Research a company's competitors.")
    parser.add_argument("--company", default=defaults.company)
    parser.add_argument("--category", default=defaults.category)
    parser.add_argument("--geography", default=defaults.geography)
    parser.add_argument("--competitors", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--news-days", type=int, choices=(30, 90, 180, 365), default=90)
    parser.add_argument(
        "--providers",
        nargs="+",
        type=SearchProviderName,
        choices=list(SearchProviderName),
        help="search providers to use, in order (default: all with a key in .env)",
    )
    parser.add_argument(
        "--no-sentiment", action="store_true", help="skip customer reviews (saves searches)"
    )
    args = parser.parse_args(arguments)
    request = ResearchRequest(
        company=args.company,
        category=args.category,
        geography=args.geography,
        competitor_count=args.competitors,
        news_days=args.news_days,
        customer_sentiment=not args.no_sentiment,
    )
    return request, args.providers


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows terminals may default to less
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    logging.getLogger("agents").setLevel(logging.INFO)

    try:
        request, providers = parse_arguments()
        settings = load_settings()
        usage = UsageCounter()
        llm = create_llm(settings, usage=usage)
        search = create_search_service(settings, providers)
        check_model_supports_structured_output(settings.openrouter_model)
    except (ConfigurationError, ValidationError) as error:
        print(f"[FIX]  {error}")
        return 1
    except httpx.HTTPError as error:
        print(f"[FAIL] Could not reach OpenRouter: {type(error).__name__}")
        return 1

    print(f"LIVE research: {request.company} (at most {settings.max_search_calls} searches)")
    report = None
    started = time.monotonic()
    graph = build_graph(llm, search, settings.max_research_retries)
    for update in graph.stream(new_state(request), stream_mode="updates"):
        for changes in update.values():
            for event in changes.get("events", []):
                brand = f" [{event.brand}]" if event.brand else ""
                print(f"[{event.status.value.upper()}] {event.agent}{brand}: {event.message}")
            report = changes.get("report") or report

    used = usage.summary(settings.openrouter_model)
    report = report.model_copy(update={"usage": used})
    print("\n" + to_markdown(report))
    markdown_path, json_path = save_report(report)
    print(f"Search calls used: {search.calls}   Time: {time.monotonic() - started:.0f} seconds")
    print(f"Saved: {markdown_path}\n       {json_path}")
    return 0 if report.products else 1


if __name__ == "__main__":
    sys.exit(main())
