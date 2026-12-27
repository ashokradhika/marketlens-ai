"""Agent 1: finds and ranks direct competitors from live search results."""

import logging

from langchain_core.language_models import BaseChatModel

from agents.common import cited_sources, domain_of, ids, is_on_domain, mentions, squash
from models.drafts import CompetitorDraft, DiscoveryDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    Competitor,
    OverlapScores,
    Source,
    WorkflowError,
)
from prompts.discovery_prompt import DISCOVERY_SYSTEM, discovery_user
from services.llm_service import LLMError, ask_structured
from tools.search_provider import SearchQuery, SearchService
from workflows.state import ResearchState, merge_sources

AGENT = "Competitor Discovery"
logger = logging.getLogger(__name__)


def discover_competitors(state: ResearchState, llm: BaseChatModel, search: SearchService) -> dict:
    request = state["request"]
    found: dict[str, Source] = {}
    errors: list[WorkflowError] = []
    calls = 0

    for text in state["plan"].discovery_queries:
        logger.info("Searching: %s", text)
        outcome = search.search(SearchQuery(text), use_all=True)
        calls += outcome.calls
        errors += [WorkflowError(agent=AGENT, message=message) for message in outcome.errors]
        found = merge_sources(found, {s.source_id: s for s in outcome.sources})

    sources = list(found.values())
    competitors: list[Competitor] = []
    primary_website = None
    if not sources:
        errors.append(WorkflowError(agent=AGENT, message="Searches returned no sources"))
    else:
        logger.info("Ranking competitors from %d sources", len(sources))
        try:
            draft = ask_structured(
                llm, DiscoveryDraft, DISCOVERY_SYSTEM, discovery_user(request, sources)
            )
            competitors = select_competitors(
                draft.competitors, sources, request.company, request.competitor_count
            )
            primary_website = verified_website(draft.primary_official_website, sources)
            if not competitors:
                errors.append(
                    WorkflowError(agent=AGENT, message="No competitor was supported by a source")
                )
        except LLMError as error:
            errors.append(WorkflowError(agent=AGENT, message=str(error)))

    return {
        "sources": found,
        "competitors": competitors,
        "primary_website": primary_website,
        "errors": errors,
        "events": [
            AgentEvent(
                agent=AGENT,
                status=AgentStatus.COMPLETED if competitors else AgentStatus.FAILED,
                message=f"Selected: {', '.join(c.name for c in competitors) or 'none'}",
                search_calls=calls,
            )
        ],
    }


def select_competitors(
    drafts: list[CompetitorDraft], sources: list[Source], company: str, count: int
) -> list[Competitor]:
    """Keep supported competitors only, then rank them by calculated score."""
    selected: dict[str, Competitor] = {}
    own_name = squash(company)
    for draft in drafts:
        name = squash(draft.name)
        is_self = own_name.startswith(name) or name.startswith(own_name)
        # A citation counts only if that page really mentions the competitor.
        evidence = [s for s in cited_sources(draft.source_numbers, sources) if mentions(s, name)]
        if not name or is_self or not evidence or name in selected:
            continue
        selected[name] = Competitor(
            name=draft.name,
            official_website=verified_website(draft.official_website, sources),
            product_categories=draft.product_categories,
            overlap=OverlapScores(
                product_portfolio=_score(draft.product_portfolio_overlap),
                target_customer=_score(draft.target_customer_overlap),
                geographic_presence=_score(draft.geographic_presence_overlap),
                pricing_segment=_score(draft.pricing_segment_overlap),
                distribution_channel=_score(draft.distribution_channel_overlap),
            ),
            reason=draft.reason,
            source_ids=ids(evidence),
        )
    return sorted(selected.values(), key=lambda c: c.relevance_score, reverse=True)[:count]


def verified_website(url: str, sources: list[Source]) -> str | None:
    """Accept a website only if its domain was seen in the search results."""
    domain = domain_of(url)
    if domain and any(is_on_domain(s.url, domain) or domain in s.excerpt.lower() for s in sources):
        return f"https://{domain}"
    return None


def _score(value: int) -> int:
    return max(0, min(100, value))
