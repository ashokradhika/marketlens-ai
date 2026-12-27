"""Connects the agents into a LangGraph workflow.

START -> plan -> discover -> create_tasks -> [worker per brand, in parallel]
      -> validate -> sentiment -> strategy -> review -> report -> END
            |  ^
            v  |   when something important is missing, at most `max_retries` times
      create_retry_tasks -> [worker per brand with a gap]

If planning or discovery fails, the graph goes straight to the report, so
no money is spent researching without a plan or competitors.
"""

import operator
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from agents.competitor_discovery import discover_competitors
from agents.customer_sentiment import analyze_sentiment
from agents.evidence_validator import validate_evidence
from agents.information_extraction import extract_brand
from agents.orchestrator import compile_report, create_retry_tasks, create_tasks, plan_research
from agents.strategy_analyst import analyze_strategy
from agents.strategy_reviewer import review_strategy
from agents.web_research import research_brand
from models.schemas import AgentEvent, AgentStatus, ResearchRequest, ResearchTask, WorkflowError
from tools.search_provider import SearchService
from workflows.state import ResearchState


class WorkerInput(TypedDict):
    """What one parallel worker receives. It does not see the whole state."""

    task: ResearchTask
    request: ResearchRequest
    known_source_ids: set[str]


def build_graph(
    llm: BaseChatModel, search: SearchService, max_retries: int = 2
) -> CompiledStateGraph:
    """Tests pass in fakes for `llm` and `search`, so they run offline."""

    def plan(state: ResearchState) -> dict:
        return plan_research(state, llm)

    def discover(state: ResearchState) -> dict:
        return discover_competitors(state, llm, search)

    def worker(data: WorkerInput) -> dict:
        """Agents 2 and 3 for one brand: collect pages, then extract facts."""
        task, request = data["task"], data["request"]
        try:
            found = research_brand(task, request, search, data["known_source_ids"])
            pages = list(found["sources"].values())
            return _combine(found, extract_brand(task.brand, pages, request, llm)) if pages else found
        except Exception as error:  # one broken worker must not stop the others
            message = f"Unexpected {type(error).__name__}: {error}"
            return {
                "errors": [WorkflowError(agent="Research Worker", brand=task.brand, message=message)],
                "events": [
                    AgentEvent(
                        agent="Research Worker", brand=task.brand, status=AgentStatus.FAILED
                    )
                ],
            }

    def validate(state: ResearchState) -> dict:
        return validate_evidence(state, llm)

    def sentiment(state: ResearchState) -> dict:
        return analyze_sentiment(state, llm, search)

    def strategy(state: ResearchState) -> dict:
        return analyze_strategy(state, llm)

    def review(state: ResearchState) -> dict:
        return review_strategy(state, llm)

    def start_workers(state: ResearchState) -> list[Send]:
        """Send starts one worker per task, and LangGraph runs them in parallel."""
        return [
            Send(
                "worker",
                WorkerInput(
                    task=task,
                    request=state["request"],
                    # First round: read everything. Retry: read only new pages.
                    known_source_ids=set(state["sources"]) if task.is_retry else set(),
                ),
            )
            for task in state["tasks"]
        ]

    def after_validation(state: ResearchState) -> str:
        can_retry = state["retry_count"] < max_retries and search.has_calls_left
        if state["gaps"] and can_retry:
            return "create_retry_tasks"
        return "sentiment" if state["request"].customer_sentiment else "strategy"

    builder = StateGraph(ResearchState)
    builder.add_node("plan", plan)
    builder.add_node("discover", discover)
    builder.add_node("create_tasks", create_tasks)
    builder.add_node("worker", worker)
    builder.add_node("validate", validate)
    builder.add_node("create_retry_tasks", create_retry_tasks)
    builder.add_node("sentiment", sentiment)
    builder.add_node("strategy", strategy)
    builder.add_node("review", review)
    builder.add_node("report", compile_report)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan", lambda s: "discover" if s["plan"] else "report", ["discover", "report"]
    )
    builder.add_conditional_edges(
        "discover",
        lambda s: "create_tasks" if s["competitors"] else "report",
        ["create_tasks", "report"],
    )
    builder.add_conditional_edges("create_tasks", start_workers, ["worker"])
    builder.add_edge("worker", "validate")  # waits until every worker has finished
    builder.add_conditional_edges(
        "validate", after_validation, ["create_retry_tasks", "sentiment", "strategy"]
    )
    builder.add_conditional_edges("create_retry_tasks", start_workers, ["worker"])
    builder.add_edge("sentiment", "strategy")
    builder.add_conditional_edges(
        "strategy", lambda s: "review" if s["strategy"] else "report", ["review", "report"]
    )
    builder.add_edge("review", "report")
    builder.add_edge("report", END)
    return builder.compile()


def _combine(research: dict, extraction: dict) -> dict:
    """Join two updates. The only fields both agents return are lists."""
    shared = research.keys() & extraction.keys()
    return research | extraction | {k: operator.add(research[k], extraction[k]) for k in shared}
