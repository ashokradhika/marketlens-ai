"""Agent 3: turns collected pages into structured facts.

The LLM proposes facts. The code below then keeps only those that can be traced
to a page: a model number or price that is not on its cited page is dropped.
"""

import logging
from datetime import timedelta

from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from agents.common import cited_sources, contains_amount, ids, mentions, squash, text_or_none
from models.drafts import DevelopmentDraft, ExtractionDraft, PriceDraft, ProductDraft, ProfileDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    CompanyProfile,
    Development,
    PricePoint,
    Product,
    ResearchRequest,
    Source,
    WorkflowError,
    utc_now,
)
from prompts.extraction_prompt import EXTRACTION_SYSTEM, extraction_user
from services.llm_service import LLMError, ask_structured
from tools.search_provider import parse_date

AGENT = "Information Extraction"
logger = logging.getLogger(__name__)


def extract_brand(
    brand: str, sources: list[Source], request: ResearchRequest, llm: BaseChatModel
) -> dict:
    logger.info("%s | extracting facts from %d sources", brand, len(sources))
    try:
        draft = ask_structured(
            llm, ExtractionDraft, EXTRACTION_SYSTEM, extraction_user(brand, request, sources)
        )
    except LLMError as error:
        return {
            "errors": [WorkflowError(agent=AGENT, brand=brand, message=str(error))],
            "events": [AgentEvent(agent=AGENT, brand=brand, status=AgentStatus.FAILED)],
        }

    profile = build_profile(brand, draft.profile, sources)
    products = [p for d in draft.products if (p := build_product(brand, d, sources))]
    developments = [
        d
        for item in draft.developments
        if (d := build_development(brand, item, sources, request.news_days))
    ]
    dropped = len(draft.products) - len(products)
    dropped += len(draft.developments) - len(developments)
    return {
        "profiles": {brand: profile} if profile else {},
        "products": {product.key: product for product in products},
        "developments": {f"{squash(brand)}|{squash(d.headline)}": d for d in developments},
        "events": [
            AgentEvent(
                agent=AGENT,
                brand=brand,
                status=AgentStatus.COMPLETED,
                message=f"{len(products)} products, {len(developments)} developments, "
                f"{dropped} dropped by checks",
            )
        ],
    }


def build_profile(brand: str, draft: ProfileDraft, sources: list[Source]) -> CompanyProfile | None:
    evidence = cited_sources(draft.source_numbers, sources)
    if not evidence:
        return None
    return CompanyProfile(
        brand=brand,
        overview=text_or_none(draft.overview),
        target_customers=text_or_none(draft.target_customers),
        market_positioning=text_or_none(draft.market_positioning),
        product_categories=draft.product_categories,
        key_differentiators=draft.key_differentiators,
        source_ids=ids(evidence),
    )


def build_product(brand: str, draft: ProductDraft, sources: list[Source]) -> Product | None:
    evidence = cited_sources(draft.source_numbers, sources)
    if squash(draft.model_number):
        evidence = [s for s in evidence if mentions(s, draft.model_number)]
    if not evidence:
        return None
    try:
        return Product(
            brand=brand,
            name=draft.name,
            model_number=text_or_none(draft.model_number),
            category=text_or_none(draft.category),
            prices=[p for d in draft.prices if (p := build_price(d, draft, sources))],
            screen_size_inches=_screen_size(draft.screen_size_inches),
            display_type=text_or_none(draft.display_type),
            apple_carplay=draft.apple_carplay,
            android_auto=draft.android_auto,
            bluetooth=draft.bluetooth,
            gps_navigation=draft.gps_navigation,
            wireless_connectivity=text_or_none(draft.wireless_connectivity),
            audio_specifications=text_or_none(draft.audio_specifications),
            camera_support=text_or_none(draft.camera_support),
            warranty=text_or_none(draft.warranty),
            release_date=text_or_none(draft.release_date),
            source_ids=ids(evidence),
        )
    except ValidationError:
        return None


def build_price(
    draft: PriceDraft, product: ProductDraft, sources: list[Source]
) -> PricePoint | None:
    """Keep a price only if one cited page shows both the amount and the product."""
    product_label = product.model_number if squash(product.model_number) else product.name
    evidence = [
        s
        for s in cited_sources(draft.source_numbers, sources)
        if contains_amount(s, draft.amount) and mentions(s, product_label)
    ]
    if not evidence:
        return None
    try:
        return PricePoint(
            amount=draft.amount,
            currency=draft.currency.strip().upper(),
            price_type=draft.price_type,
            retailer=text_or_none(draft.retailer),
            availability=text_or_none(draft.availability),
            source_ids=ids(evidence),
        )
    except ValidationError:
        return None


def build_development(
    brand: str, draft: DevelopmentDraft, sources: list[Source], news_days: int
) -> Development | None:
    evidence = cited_sources(draft.source_numbers, sources)
    if not evidence or not draft.headline.strip():
        return None
    published = [s.published_date for s in evidence if s.published_date]
    event_date = parse_date(draft.event_date) or (max(published) if published else None)
    if event_date and event_date < utc_now().date() - timedelta(days=news_days):
        return None
    return Development(
        brand=brand,
        kind=draft.kind,
        headline=draft.headline,
        summary=draft.summary,
        event_date=event_date,
        source_ids=ids(evidence),
    )


def _screen_size(text: str) -> float | None:
    try:
        size = float(text.strip().rstrip('"'))
    except ValueError:
        return None
    return size if 0 < size <= 30 else None
