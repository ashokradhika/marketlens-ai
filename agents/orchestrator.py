"""The orchestrator plans the work, hands out tasks and compiles the report."""

import logging
from collections import defaultdict

from langchain_core.language_models import BaseChatModel

from agents.common import domain_of
from models.drafts import QueryPlanDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    FinalReport,
    PlannedQuery,
    QueryPlan,
    ResearchTask,
    WorkflowError,
    utc_now,
)
from prompts.planning_prompt import PLANNING_SYSTEM, planning_user
from services.llm_service import LLMError, ask_structured
from workflows.state import ResearchState

AGENT = "Orchestrator"
MAX_DISCOVERY_QUERIES = 4
MAX_BRAND_QUERIES = 6
logger = logging.getLogger(__name__)


def plan_research(state: ResearchState, llm: BaseChatModel) -> dict:
    logger.info("Planning research for %s", state["request"].company)
    try:
        draft = ask_structured(
            llm, QueryPlanDraft, PLANNING_SYSTEM, planning_user(state["request"], utc_now().date())
        )
        plan = clean_plan(draft)
    except LLMError as error:
        return {
            "errors": [WorkflowError(agent=AGENT, message=str(error))],
            "events": [
                AgentEvent(agent=AGENT, status=AgentStatus.FAILED, message="Planning failed")
            ],
        }
    message = (
        f"Planned {len(plan.discovery_queries)} discovery searches and "
        f"{len(plan.brand_queries)} per brand"
    )
    return {
        "plan": plan,
        "events": [AgentEvent(agent=AGENT, status=AgentStatus.COMPLETED, message=message)],
    }


def clean_plan(draft: QueryPlanDraft) -> QueryPlan:
    """Apply the search limits, whatever the LLM returned."""
    discovery = [q.strip() for q in draft.discovery_queries if q.strip()][:MAX_DISCOVERY_QUERIES]
    brand_queries = [
        PlannedQuery(
            text=q.text if "{brand}" in q.text else f"{{brand}} {q.text}", kind=q.kind
        )
        for q in draft.brand_queries
        if q.text.strip()
    ][:MAX_BRAND_QUERIES]
    if not discovery or not brand_queries:
        raise LLMError("The research plan contained no usable searches.")
    return QueryPlan(discovery_queries=discovery, brand_queries=brand_queries)


def create_tasks(state: ResearchState) -> dict:
    """One task per brand. Every brand gets the same searches, for fairness."""
    brands = [(state["request"].company, state["primary_website"])]
    brands += [(c.name, c.official_website) for c in state["competitors"]]
    tasks = [
        ResearchTask(
            brand=brand,
            official_domain=domain_of(website),
            queries=[
                PlannedQuery(text=q.text.replace("{brand}", brand), kind=q.kind)
                for q in state["plan"].brand_queries
            ],
        )
        for brand, website in brands
    ]
    message = f"Created {len(tasks)} research tasks"
    return {
        "tasks": tasks,
        "past_queries": [q.text for task in tasks for q in task.queries],
        "events": [AgentEvent(agent=AGENT, status=AgentStatus.COMPLETED, message=message)],
    }


def create_retry_tasks(state: ResearchState) -> dict:
    """Turn the validator's gaps into small, focused research tasks."""
    websites = {c.name: c.official_website for c in state["competitors"]}
    websites[state["request"].company] = state["primary_website"]
    queries: dict[str, list[PlannedQuery]] = defaultdict(list)
    for gap in state["gaps"]:
        queries[gap.brand].append(PlannedQuery(text=gap.suggested_query, kind="web"))
    tasks = [
        ResearchTask(
            brand=brand,
            queries=items,
            official_domain=domain_of(websites.get(brand)),
            is_retry=True,
        )
        for brand, items in queries.items()
    ]
    retry = state["retry_count"] + 1
    message = f"Extra research round {retry}: {len(state['gaps'])} focused searches"
    return {
        "tasks": tasks,
        "retry_count": retry,
        "past_queries": [q.text for task in tasks for q in task.queries],
        "events": [AgentEvent(agent=AGENT, status=AgentStatus.COMPLETED, message=message)],
    }


def compile_report(state: ResearchState) -> dict:
    """Gather whatever was found. Works for partial results after failures."""
    done = AgentEvent(agent=AGENT, status=AgentStatus.COMPLETED, message="Report compiled")
    report = FinalReport(
        research_id=state["research_id"],
        mode="live",
        request=state["request"],
        competitors=state["competitors"],
        profiles=state["validated_profiles"],
        products=state["validated_products"],
        developments=state["validated_developments"],
        findings=state["findings"],
        rejected=state["rejected"],
        sentiment=state["sentiment"],
        strategy=state["strategy"],
        unresolved_gaps=state["gaps"],
        retry_rounds=state["retry_count"],
        sources=state["sources"],
        errors=state["errors"],
        events=[*state["events"], done],
    )
    return {"report": report, "events": [done]}
