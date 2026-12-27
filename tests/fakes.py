"""Offline stand-ins for the LLM and web search, using fictional brands."""

import re

from models.drafts import (
    AdviceDraft,
    CompetitorDraft,
    DevelopmentDraft,
    DiscoveryDraft,
    ExtractionDraft,
    GapDraft,
    GapReviewDraft,
    InsightDraft,
    MarketDraft,
    PlannedQueryDraft,
    PointVerdictDraft,
    PriceDraft,
    ProductDraft,
    ProfileDraft,
    QueryPlanDraft,
    RecommendationDraft,
    ReviewDraft,
    ValidationDraft,
    VerdictDraft,
)
from models.schemas import SearchProviderName, Source
from tools.search_provider import SearchProvider


class FakeLLM:
    """Returns a prepared answer per schema. An Exception is raised instead."""

    def __init__(self, answers: dict):
        self.answers = answers
        self.prompts: list[str] = []

    def with_structured_output(self, schema, method, strict):
        assert method == "json_schema" and strict
        return _FakeCall(self, schema)


class _FakeCall:
    def __init__(self, llm: FakeLLM, schema: type):
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        self.llm.prompts.append(messages[-1][1])
        answer = self.llm.answers[self.schema]
        if callable(answer):
            answer = answer(messages[-1][1])
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeProvider(SearchProvider):
    """`respond` receives the query and returns sources, or raises an error."""

    def __init__(self, respond, name=SearchProviderName.TAVILY):
        self.respond, self.name, self.queries = respond, name, []

    def search(self, query):
        self.queries.append(query)
        return self.respond(query)


def page(url="https://example.com/a", excerpt="text", title="Page", **extra) -> Source:
    return Source(title=title, url=url, excerpt=excerpt, provider="tavily", **extra)


def plan_draft() -> QueryPlanDraft:
    return QueryPlanDraft(
        discovery_queries=["Acme rivals"],
        brand_queries=[
            PlannedQueryDraft(text="{brand} receivers", kind="official"),
            PlannedQueryDraft(text="{brand} news", kind="news"),
        ],
    )


def competitor_draft(name="Bolt", numbers=(1,), score=50, website="") -> CompetitorDraft:
    return CompetitorDraft(
        name=name,
        official_website=website,
        product_categories=["receivers"],
        product_portfolio_overlap=score,
        target_customer_overlap=score,
        geographic_presence_overlap=score,
        pricing_segment_overlap=score,
        distribution_channel_overlap=score,
        reason="Similar range",
        source_numbers=list(numbers),
    )


def discovery_draft(*competitors, website="") -> DiscoveryDraft:
    return DiscoveryDraft(primary_official_website=website, competitors=list(competitors))


def price_draft(amount=399.99, numbers=(1,), **extra) -> PriceDraft:
    values = {"currency": "USD", "price_type": "retail", "retailer": "Shop", "availability": ""}
    return PriceDraft(amount=amount, source_numbers=list(numbers), **(values | extra))


def product_draft(model="X-100", numbers=(1,), prices=(), **extra) -> ProductDraft:
    values = dict(
        name="Receiver", model_number=model, category="", prices=list(prices),
        screen_size_inches="6.8", display_type="", apple_carplay="wireless",
        android_auto="unknown", bluetooth="yes", gps_navigation="unknown",
        wireless_connectivity="", audio_specifications="", camera_support="",
        warranty="", release_date="", source_numbers=list(numbers),
    )  # fmt: skip
    return ProductDraft(**(values | extra))


def development_draft(event_date="", numbers=(1,), headline="Launch") -> DevelopmentDraft:
    return DevelopmentDraft(
        kind="product_launch",
        headline=headline,
        summary="A launch",
        event_date=event_date,
        source_numbers=list(numbers),
    )


def extraction_draft(products=(), developments=()) -> ExtractionDraft:
    return ExtractionDraft(
        profile=ProfileDraft(
            overview="Makes receivers", target_customers="", market_positioning="",
            product_categories=[], key_differentiators=[], source_numbers=[1],
        ),
        products=list(products),
        developments=list(developments),
    )  # fmt: skip


def verdicts(judge=lambda claim: "supported"):
    """A fake fact checker: `judge` turns the text of a claim into a verdict."""

    def answer(prompt: str) -> ValidationDraft:
        claims = re.findall(r"^(\d+)\. (.*)$", prompt.split("<source")[0], flags=re.M)
        pages = len(re.findall(r"<source number", prompt))
        return ValidationDraft(
            verdicts=[
                VerdictDraft(
                    claim_number=int(number),
                    verdict=judge(claim),
                    source_numbers=list(range(1, pages + 1)),
                    reason="",
                )
                for number, claim in claims
            ]
        )

    return answer


def gap_draft(*items) -> GapReviewDraft:
    return GapReviewDraft(
        gaps=[GapDraft(brand=b, missing="No price", suggested_query=q) for b, q in items]
    )


def insight(statement="Point", numbers=(1,)) -> InsightDraft:
    return InsightDraft(
        statement=statement, rationale="Because", finding_numbers=list(numbers), search_terms=""
    )


def review(judge=lambda point: ("holds", "")):
    """A fake strategy reviewer: `judge` turns a point into (verdict, reason)."""

    def answer(prompt: str) -> ReviewDraft:
        text = prompt.split("Strategy points to review:")[1].split("Passages from")[0]
        has_passages = "<passage" in prompt
        verdicts = []
        for number, point in re.findall(r"^(\d+)\. (.*)$", text, flags=re.M):
            verdict, reason = judge(point)
            verdicts.append(
                PointVerdictDraft(
                    point_number=int(number), verdict=verdict, reason=reason,
                    finding_numbers=[], passage_numbers=[1] if has_passages else [],
                )
            )  # fmt: skip
        return ReviewDraft(verdicts=verdicts)

    return answer


def strategy_drafts(**changes) -> dict:
    """Both halves of the strategy, ready for FakeLLM. Pass any field to change it."""
    advice = RecommendationDraft(
        statement="Add a feature", rationale="Rival has it", finding_numbers=[1],
        search_terms="feature; new feature", priority="high",
    )  # fmt: skip
    given = {"strengths": [insight("Strong range")], "recommendations": [advice]} | changes
    return {
        schema: schema(
            **{
                name: given.get(name, "Similar" if field.annotation is str else [])
                for name, field in schema.model_fields.items()
            }
        )
        for schema in (MarketDraft, AdviceDraft)
    }
