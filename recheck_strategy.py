"""Rewrites and reviews the strategy of a saved report. No web searches.

Uses about five paid OpenRouter calls, so it is a cheap way to test changes to the
strategy prompts. The saved report is not changed.

Newest report:   .venv\\Scripts\\python.exe recheck_strategy.py
Another report:  .venv\\Scripts\\python.exe recheck_strategy.py reports\\<name>.json
"""

import sys
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from agents.strategy_analyst import analyze_strategy
from agents.strategy_reviewer import review_strategy
from config.settings import ConfigurationError, load_settings
from models.schemas import FinalReport
from services.llm_service import UsageCounter, create_llm
from services.report_service import REPORTS_DIR, to_markdown
from workflows.state import new_state


def recheck(report: FinalReport, llm: BaseChatModel) -> FinalReport:
    state = new_state(report.request) | {
        "competitors": report.competitors,
        "findings": report.findings,
        "gaps": report.unresolved_gaps,
        "sources": report.sources,
    }
    results = [analyze_strategy(state, llm)]
    if strategy := results[0].get("strategy"):
        results.append(review_strategy(state | {"strategy": strategy}, llm))
    return report.model_copy(
        update={
            "strategy": results[-1].get("strategy"),
            "errors": [e for result in results for e in result.get("errors", [])],
            "events": [e for result in results for e in result["events"]],
        }
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows terminals may default to less
    saved = sorted(REPORTS_DIR.glob("*.json"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else saved[-1] if saved else None
    if path is None or not path.exists():
        print("[FIX]  No saved report found. Run research first.")
        return 1
    try:
        settings, usage = load_settings(), UsageCounter()
        llm = create_llm(settings, usage=usage)
    except ConfigurationError as error:
        print(f"[FIX]  {error}")
        return 1

    print(f"Redoing the strategy of {path.name} (paid OpenRouter calls, no searches)")
    report = recheck(FinalReport.model_validate_json(path.read_text(encoding="utf-8")), llm)
    for event in report.events:
        print(f"[{event.status.value.upper()}] {event.agent}: {event.message}")
    # A subfolder keeps these copies out of the dashboard's report list.
    output = REPORTS_DIR / "strategy-checks" / f"{path.stem}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown = to_markdown(report)
    output.write_text(markdown, encoding="utf-8")
    print("\n## Strategy" + markdown.split("## Strategy", 1)[1].split("\n## ", 1)[0])
    used = usage.summary(settings.openrouter_model)
    cost = "not reported" if used.cost_usd is None else f"${used.cost_usd:.3f}"
    print(f"AI calls: {used.llm_calls}   Cost: {cost}   Time: {used.seconds:.0f} seconds")
    print(f"Saved: {output}")
    return 0 if report.strategy else 1


if __name__ == "__main__":
    sys.exit(main())
