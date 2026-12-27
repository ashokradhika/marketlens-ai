"""What we ask the LLM to fill in, before checking.

These are deliberately simpler than models/schemas.py. LLM hosts support only a
limited set of JSON rules, so every field here is required and "unknown" is an
empty string. Our code then checks each item and builds the strict version.

`source_numbers` refers to the [1], [2]... labels in the prompt. The LLM never
writes URLs for citations, so it cannot invent one.
"""

from typing import Literal

from models.schemas import (
    CommentKind,
    DevelopmentType,
    FeatureSupport,
    PointVerdict,
    PriceType,
    ReviewTheme,
    StrictModel,
    Verdict,
)


class PlannedQueryDraft(StrictModel):
    text: str
    kind: Literal["official", "web", "news"]


class QueryPlanDraft(StrictModel):
    discovery_queries: list[str]
    brand_queries: list[PlannedQueryDraft]


class CompetitorDraft(StrictModel):
    name: str
    official_website: str
    product_categories: list[str]
    product_portfolio_overlap: int
    target_customer_overlap: int
    geographic_presence_overlap: int
    pricing_segment_overlap: int
    distribution_channel_overlap: int
    reason: str
    source_numbers: list[int]


class DiscoveryDraft(StrictModel):
    primary_official_website: str
    competitors: list[CompetitorDraft]


class ProfileDraft(StrictModel):
    overview: str
    target_customers: str
    market_positioning: str
    product_categories: list[str]
    key_differentiators: list[str]
    source_numbers: list[int]


class PriceDraft(StrictModel):
    amount: float
    currency: str
    price_type: PriceType
    retailer: str
    availability: str
    source_numbers: list[int]


class ProductDraft(StrictModel):
    name: str
    model_number: str
    category: str
    prices: list[PriceDraft]
    screen_size_inches: str
    display_type: str
    apple_carplay: FeatureSupport
    android_auto: FeatureSupport
    bluetooth: FeatureSupport
    gps_navigation: FeatureSupport
    wireless_connectivity: str
    audio_specifications: str
    camera_support: str
    warranty: str
    release_date: str
    source_numbers: list[int]


class DevelopmentDraft(StrictModel):
    kind: DevelopmentType
    headline: str
    summary: str
    event_date: str
    source_numbers: list[int]


class ExtractionDraft(StrictModel):
    profile: ProfileDraft
    products: list[ProductDraft]
    developments: list[DevelopmentDraft]


class VerdictDraft(StrictModel):
    claim_number: int
    verdict: Verdict
    source_numbers: list[int]
    reason: str


class ValidationDraft(StrictModel):
    verdicts: list[VerdictDraft]


class GapDraft(StrictModel):
    brand: str
    missing: str
    suggested_query: str


class GapReviewDraft(StrictModel):
    gaps: list[GapDraft]


class InsightDraft(StrictModel):
    statement: str
    rationale: str
    finding_numbers: list[int]
    search_terms: str  # separated by semicolons


class RecommendationDraft(InsightDraft):
    priority: Literal["high", "medium", "low"]


# The strategy is written in two halves, because AI providers reject one answer
# format with all of these lists. A single list with a "section" field is accepted,
# but then the AI fills the first section and forgets the others.


class MarketDraft(StrictModel):
    brand_comparison: str
    pricing_analysis: str
    positioning_analysis: str
    competitive_advantages: list[InsightDraft]
    feature_gaps: list[InsightDraft]
    innovation_opportunities: list[InsightDraft]
    competitive_threats: list[InsightDraft]


class AdviceDraft(StrictModel):
    strengths: list[InsightDraft]
    weaknesses: list[InsightDraft]
    opportunities: list[InsightDraft]
    threats: list[InsightDraft]
    recommendations: list[RecommendationDraft]


class PointVerdictDraft(StrictModel):
    point_number: int
    verdict: PointVerdict
    finding_numbers: list[int]
    passage_numbers: list[int]
    reason: str


class ReviewDraft(StrictModel):
    verdicts: list[PointVerdictDraft]


class CommentDraft(StrictModel):
    theme: ReviewTheme
    kind: CommentKind
    summary: str
    quote: str


class CustomerReviewDraft(StrictModel):
    source_number: int
    product: str
    comments: list[CommentDraft]


class SentimentDraft(StrictModel):
    reviews: list[CustomerReviewDraft]
