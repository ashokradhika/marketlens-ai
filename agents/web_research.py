"""Agent 2: collects web pages and news about one brand."""

import logging

from agents.common import domain_of, is_on_domain, squash
from models.schemas import (
    AgentEvent,
    AgentStatus,
    PlannedQuery,
    ResearchRequest,
    ResearchTask,
    Source,
    SourceType,
    WorkflowError,
)
from tools.search_provider import SearchQuery, SearchService
from workflows.state import merge_sources

AGENT = "Web Research"
logger = logging.getLogger(__name__)

# Used only to label sources. Unknown sites are labelled "other".
KNOWN_SITES = {
    SourceType.RETAILER: ("crutchfield.com", "bestbuy.com", "amazon.com", "walmart.com", "ebay.com"),
    SourceType.PRESS_RELEASE: ("prnewswire.com", "businesswire.com", "globenewswire.com"),
}


def research_brand(
    task: ResearchTask,
    request: ResearchRequest,
    search: SearchService,
    known_source_ids: set[str] = frozenset(),
) -> dict:
    """Run the task's searches. Pages in `known_source_ids` were read already."""
    found: dict[str, Source] = {}
    errors: list[WorkflowError] = []
    calls = 0

    for planned in task.queries:
        logger.info("%s | searching: %s", task.brand, planned.text)
        outcome = search.search(_to_query(planned, task, request))
        calls += outcome.calls
        errors += [
            WorkflowError(agent=AGENT, brand=task.brand, message=message)
            for message in outcome.errors
        ]
        for source in outcome.sources:
            is_new = source.source_id not in known_source_ids
            if is_new and not is_excluded(source, request.excluded_topics):
                labelled = source.model_copy(
                    update={"source_type": classify(source, task.official_domain, task.brand)}
                )
                found = merge_sources(found, {source.source_id: labelled})

    return {
        "sources": found,
        "brand_sources": {task.brand: list(found)},
        "errors": errors,
        "events": [
            AgentEvent(
                agent=AGENT,
                brand=task.brand,
                status=AgentStatus.COMPLETED if found or not errors else AgentStatus.FAILED,
                message=f"Collected {len(found)} new sources",
                search_calls=calls,
            )
        ],
    }


def _to_query(planned: PlannedQuery, task: ResearchTask, request: ResearchRequest) -> SearchQuery:
    if planned.kind == "news":
        return SearchQuery(planned.text, topic="news", news_days=request.news_days)
    if planned.kind == "official" and task.official_domain:
        return SearchQuery(planned.text, include_domains=(task.official_domain,))
    return SearchQuery(planned.text)


def is_excluded(source: Source, topics: list[str]) -> bool:
    """True if the page title or website is about an out-of-scope topic."""
    place = squash(source.title) + " " + squash(domain_of(source.url) or "")
    return any(squash(topic) in place for topic in topics if squash(topic))


def classify(source: Source, official_domain: str | None, brand: str) -> SourceType:
    # A brand can own several sites, such as usa.pioneer and pioneerelectronics.com.
    # Compare the whole site name, so "kenwood-deals.com" is not accepted.
    host_parts = (domain_of(source.url) or "").split(".")
    is_brand_site = len(host_parts) >= 2 and host_parts[-2] == squash(brand)
    if is_brand_site or is_on_domain(source.url, official_domain):
        return SourceType.MANUFACTURER
    for source_type, domains in KNOWN_SITES.items():
        if any(is_on_domain(source.url, domain) for domain in domains):
            return source_type
    return source.source_type
