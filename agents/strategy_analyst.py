"""Agent 5: interprets the validated findings and recommends actions.

Everything here is AI interpretation, and is stored and labelled separately from
the findings. Each point must refer to at least one finding, or it is dropped.
"""

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import ContextThreadPoolExecutor

from models.drafts import AdviceDraft, InsightDraft, MarketDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    Finding,
    Insight,
    Recommendation,
    StrategyAnalysis,
    SwotAnalysis,
    WorkflowError,
    utc_now,
)
from prompts.strategy_prompt import STRATEGY_SYSTEM, strategy_user
from services.llm_service import LLMError, ask_structured
from workflows.state import ResearchState

AGENT = "Competitive Strategy"
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
logger = logging.getLogger(__name__)


def analyze_strategy(state: ResearchState, llm: BaseChatModel) -> dict:
    findings = state["findings"]
    if not findings:
        return _failed("There were no validated findings to analyse")
    logger.info("Analysing strategy from %d findings", len(findings))
    prompt = strategy_user(
        state["request"], [c.name for c in state["competitors"]], findings, state["gaps"], utc_now().date()
    )

    def ask(schema: type[MarketDraft] | type[AdviceDraft]) -> MarketDraft | AdviceDraft:
        return ask_structured(llm, schema, STRATEGY_SYSTEM, prompt)

    try:
        with ContextThreadPoolExecutor(max_workers=2) as pool:
            market, advice = pool.map(ask, (MarketDraft, AdviceDraft))
    except LLMError as error:
        return _failed(str(error))
    strategy = build_strategy(market, advice, findings)
    message = f"{len(strategy.recommendations)} recommendations"
    return {
        "strategy": strategy,
        "events": [AgentEvent(agent=AGENT, status=AgentStatus.COMPLETED, message=message)],
    }


def build_strategy(
    market: MarketDraft, advice: AdviceDraft, findings: list[Finding]
) -> StrategyAnalysis:
    def points(items: list[InsightDraft], kind: type[Insight] = Insight) -> list:
        """Keep only points that refer to at least one real finding."""
        return [
            kind(
                statement=_without_numbers(item.statement),
                rationale=_without_numbers(item.rationale),
                source_ids=cited,
                search_terms=[t.strip() for t in item.search_terms.split(";") if t.strip()],
                **({"priority": item.priority} if kind is Recommendation else {}),
            )
            for item in items
            if (cited := _sources_of(item, findings))
        ]

    recommendations = points(advice.recommendations, Recommendation)
    return StrategyAnalysis(
        brand_comparison=_without_numbers(market.brand_comparison),
        pricing_analysis=_without_numbers(market.pricing_analysis),
        positioning_analysis=_without_numbers(market.positioning_analysis),
        competitive_advantages=points(market.competitive_advantages),
        feature_gaps=points(market.feature_gaps),
        innovation_opportunities=points(market.innovation_opportunities),
        competitive_threats=points(market.competitive_threats),
        swot=SwotAnalysis(
            strengths=points(advice.strengths),
            weaknesses=points(advice.weaknesses),
            opportunities=points(advice.opportunities),
            threats=points(advice.threats),
        ),
        recommendations=sorted(recommendations, key=lambda r: PRIORITY_ORDER[r.priority]),
    )


def _sources_of(item: InsightDraft, findings: list[Finding]) -> list[str]:
    cited = [findings[n - 1] for n in item.finding_numbers if 1 <= n <= len(findings)]
    return list(dict.fromkeys(i for finding in cited for i in finding.source_ids))


def _without_numbers(text: str) -> str:
    """Remove "(36, 37)": finding numbers mean nothing to someone reading the report."""
    return re.sub(r"\s*\((?:findings? )?\d{1,3}(?:(?:, | and )\d{1,3})*\)", "", text)


def _failed(message: str) -> dict:
    return {
        "errors": [WorkflowError(agent=AGENT, message=message)],
        "events": [AgentEvent(agent=AGENT, status=AgentStatus.FAILED, message=message)],
    }
