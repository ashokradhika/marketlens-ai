"""The shared notebook that every agent reads from and writes to.

An agent returns only the fields it changed. For most fields the new value
replaces the old one. Fields marked `Annotated[type, reducer]` are different:
parallel workers may write them at the same moment, so the reducer function
tells LangGraph how to combine the updates instead of losing one.
"""

import operator
from typing import Annotated, TypedDict, TypeVar
from uuid import uuid4

from models.schemas import (
    AgentEvent,
    BrandSentiment,
    ClaimCheck,
    CompanyProfile,
    Competitor,
    Development,
    FeatureSupport,
    FinalReport,
    Finding,
    Product,
    QueryPlan,
    RejectedClaim,
    ResearchGap,
    ResearchRequest,
    ResearchTask,
    Source,
    SourceType,
    StrategyAnalysis,
    WorkflowError,
)


# Three full versions of a page. More would cost LLM tokens for little gain.
MAX_MERGED_CHARS = 18_000


def merge_sources(old: dict[str, Source], new: dict[str, Source]) -> dict[str, Source]:
    """Combine sources by ID. For the same page, keep the text of every version.

    Two searches can return different parts of one page. Dropping one part would
    remove the evidence for facts that were extracted from it.

    Discovery cannot tell which sites are official, so a page it labelled
    "other" takes the better label if a brand's researcher finds it too.
    """
    merged = dict(old)
    for source_id, source in new.items():
        current = merged.get(source_id)
        if current is None:
            merged[source_id] = source
            continue
        best = current
        if source.excerpt not in current.excerpt:
            text = f"{current.excerpt}\n\n{source.excerpt}"
            if current.excerpt in source.excerpt:
                text = source.excerpt
            best = current.model_copy(update={"excerpt": text[:MAX_MERGED_CHARS]})
        if best.published_date is None and source.published_date:
            best = best.model_copy(update={"published_date": source.published_date})
        labels = [s.source_type for s in (source, current) if s.source_type != SourceType.OTHER]
        merged[source_id] = best.model_copy(update={"source_type": labels[0]}) if labels else best
    return merged


Fact = TypeVar("Fact", CompanyProfile, Product, Development)


def merge_facts(old: dict[str, Fact], new: dict[str, Fact]) -> dict[str, Fact]:
    """Add facts from extra research without losing what was already known."""
    merged = dict(old)
    for key, fact in new.items():
        merged[key] = _merge_fact(merged[key], fact) if key in merged else fact
    return merged


def _is_more_precise(value, than) -> bool:
    """"wireless" says more than "yes", and "wired and wireless" more than either."""
    detail = {
        FeatureSupport.YES: 1,
        FeatureSupport.WIRED: 2,
        FeatureSupport.WIRELESS: 2,
        FeatureSupport.WIRED_AND_WIRELESS: 3,
    }
    if not isinstance(value, FeatureSupport) or not isinstance(than, FeatureSupport):
        return False
    return than in detail and detail.get(value, 0) > detail[than]


def _merge_fact(old: Fact, new: Fact) -> Fact:
    """Fill the gaps in `old` from `new`, and record any disagreement."""
    missing = (None, "", FeatureSupport.UNKNOWN)
    changes: dict = {}
    conflicts = dict(getattr(old, "conflicts", {}))
    for name in type(old).model_fields:
        before, after = getattr(old, name), getattr(new, name)
        if name == "conflicts" or before == after or after in missing:
            continue
        if isinstance(before, list):
            changes[name] = before + [item for item in after if item not in before]
        elif before in missing or _is_more_precise(after, before):
            changes[name] = after
        elif _is_more_precise(before, after):
            continue
        elif name == "screen_size_inches" or isinstance(before, FeatureSupport):
            conflicts[name] = f"Sources disagree: {before} or {after}"
    if conflicts:
        changes["conflicts"] = conflicts
    return old.model_copy(update=changes)


def merge_id_lists(old: dict[str, list[str]], new: dict[str, list[str]]) -> dict[str, list[str]]:
    return old | {key: list(dict.fromkeys(old.get(key, []) + ids)) for key, ids in new.items()}


class ResearchState(TypedDict):
    # Set once at the start
    research_id: str
    request: ResearchRequest

    # Written by one agent at a time: the newest value replaces the old one
    plan: QueryPlan | None
    competitors: list[Competitor]
    primary_website: str | None
    tasks: list[ResearchTask]
    findings: list[Finding]
    rejected: list[RejectedClaim]
    validated_profiles: list[CompanyProfile]
    validated_products: list[Product]
    validated_developments: list[Development]
    gaps: list[ResearchGap]
    retry_count: int
    sentiment: list[BrandSentiment] | None
    strategy: StrategyAnalysis | None
    report: FinalReport | None

    # Written by parallel workers: combined by a reducer.
    # These hold everything extracted. The `validated_` lists above hold what
    # remains after the evidence check, and are what the report uses.
    sources: Annotated[dict[str, Source], merge_sources]
    brand_sources: Annotated[dict[str, list[str]], merge_id_lists]  # brand -> source IDs
    profiles: Annotated[dict[str, CompanyProfile], merge_facts]  # key: brand
    products: Annotated[dict[str, Product], merge_facts]  # key: Product.key
    developments: Annotated[dict[str, Development], merge_facts]  # key: brand + headline
    claim_checks: Annotated[dict[str, ClaimCheck], operator.or_]  # avoids paying twice
    past_queries: Annotated[list[str], operator.add]
    events: Annotated[list[AgentEvent], operator.add]
    errors: Annotated[list[WorkflowError], operator.add]


def new_state(request: ResearchRequest) -> ResearchState:
    """Create an empty state for a new research run."""
    return ResearchState(
        research_id=uuid4().hex,
        request=request,
        plan=None,
        competitors=[],
        primary_website=None,
        tasks=[],
        findings=[],
        rejected=[],
        validated_profiles=[],
        validated_products=[],
        validated_developments=[],
        gaps=[],
        retry_count=0,
        sentiment=None,
        strategy=None,
        report=None,
        sources={},
        brand_sources={},
        profiles={},
        products={},
        developments={},
        claim_checks={},
        past_queries=[],
        events=[],
        errors=[],
    )
