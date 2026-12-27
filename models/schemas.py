"""The shapes of all data in MarketLens AI.

Pydantic checks every object when it is created. If the LLM returns a price of
"cheap" or a product claim with no source, we get an error instead of bad data.

Convention: a value we could not verify is stored as None and shown to people
as "Not available" (see `display`). Using None keeps numeric columns sortable.
"""

import hashlib
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

NOT_AVAILABLE = "Not available"


def display(value: Any) -> str:
    """Turn a possibly missing value into text for reports and tables."""
    return NOT_AVAILABLE if value is None or value == "" else str(value)


def utc_now() -> datetime:
    return datetime.now(UTC)


def normalize_url(url: str) -> str:
    """Make equivalent links identical so the same page is not counted twice."""
    parts = urlsplit(url.strip())
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in {"gclid", "fbclid"}
    ]
    host = parts.netloc.lower().removeprefix("www.")
    return urlunsplit(("https", host, parts.path.rstrip("/"), urlencode(sorted(query)), ""))


class StrictModel(BaseModel):
    """Base for all our models: reject unknown fields instead of ignoring them."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --- Fixed vocabularies ------------------------------------------------------


class SearchProviderName(StrEnum):
    TAVILY = "tavily"
    EXA = "exa"
    CONTEXT_DEV = "context_dev"


class SourceType(StrEnum):
    MANUFACTURER = "manufacturer"
    RETAILER = "retailer"
    PRESS_RELEASE = "press_release"
    NEWS = "news"
    INDUSTRY_PUBLICATION = "industry_publication"
    CUSTOMER_REVIEW = "customer_review"
    OTHER = "other"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class PriceType(StrEnum):
    MSRP = "msrp"
    RETAIL = "retail"
    SALE = "sale"
    REFERENCE = "reference"  # a store's crossed-out or "comparable value" price


class FeatureSupport(StrEnum):
    """Unknown is separate from no: missing evidence is not a missing feature."""

    WIRED_AND_WIRELESS = "wired and wireless"
    WIRELESS = "wireless"
    WIRED = "wired"
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class DevelopmentType(StrEnum):
    PRODUCT_LAUNCH = "product_launch"
    TECHNOLOGY = "technology"
    PARTNERSHIP = "partnership"
    BUSINESS = "business"
    INDUSTRY = "industry"


class AgentStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


SourceIds = Annotated[list[str], Field(min_length=1)]
Score = Annotated[int, Field(ge=0, le=100)]


# --- Request and evidence ----------------------------------------------------


class ResearchRequest(StrictModel):
    """What the user asked for."""

    company: str = Field(default="Pioneer Electronics", min_length=1)
    category: str = Field(default="automotive multimedia receivers and head units", min_length=1)
    geography: str = Field(default="United States", min_length=1)
    competitor_count: int = Field(default=3, ge=1, le=5)
    news_days: Literal[30, 90, 180, 365] = 90
    customer_sentiment: bool = True  # adds two searches per brand
    excluded_topics: list[str] = Field(default_factory=lambda: ["Pioneer DJ"])


class Source(StrictModel):
    """One retrieved web page. All search providers are converted to this shape."""

    title: str
    url: str
    provider: SearchProviderName
    excerpt: str
    source_type: SourceType = SourceType.OTHER
    published_date: date | None = None
    retrieved_at: datetime = Field(default_factory=utc_now)

    @field_validator("url")
    @classmethod
    def must_be_web_link(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("url must be a full http(s) link")
        return value

    @property
    def source_id(self) -> str:
        """Short ID made from the URL, so parallel workers always agree on it."""
        return "S" + hashlib.sha256(normalize_url(self.url).encode()).hexdigest()[:10]


# --- Agent 1: competitor discovery ------------------------------------------


class OverlapScores(StrictModel):
    """AI estimates from 0 to 100. These are not market share figures."""

    product_portfolio: Score
    target_customer: Score
    geographic_presence: Score
    pricing_segment: Score
    distribution_channel: Score


class Competitor(StrictModel):
    # Saved reports contain the calculated relevance_score. Ignore it on load
    # (it is recalculated) instead of rejecting the file.
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    official_website: str | None = None
    product_categories: list[str]
    overlap: OverlapScores
    reason: str
    source_ids: SourceIds

    @computed_field
    @property
    def relevance_score(self) -> int:
        """Weighted average, calculated by code so the LLM cannot adjust it."""
        o = self.overlap
        return round(
            0.35 * o.product_portfolio
            + 0.20 * o.target_customer
            + 0.15 * o.geographic_presence
            + 0.15 * o.pricing_segment
            + 0.15 * o.distribution_channel
        )


# --- Agent 3: extracted information -----------------------------------------


class CompanyProfile(StrictModel):
    brand: str = Field(min_length=1)
    overview: str | None = None
    target_customers: str | None = None
    market_positioning: str | None = None
    product_categories: list[str] = Field(default_factory=list)
    key_differentiators: list[str] = Field(default_factory=list)
    source_ids: SourceIds


class PricePoint(StrictModel):
    """One observed price. A product can have several, which exposes conflicts."""

    amount: float = Field(gt=0)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    price_type: PriceType
    retailer: str | None = None
    availability: str | None = None
    source_ids: SourceIds


class Product(StrictModel):
    brand: str = Field(min_length=1)
    name: str = Field(min_length=1)
    model_number: str | None = None
    category: str | None = None
    prices: list[PricePoint] = Field(default_factory=list)
    screen_size_inches: float | None = Field(default=None, gt=0, le=30)
    display_type: str | None = None
    apple_carplay: FeatureSupport = FeatureSupport.UNKNOWN
    android_auto: FeatureSupport = FeatureSupport.UNKNOWN
    bluetooth: FeatureSupport = FeatureSupport.UNKNOWN
    gps_navigation: FeatureSupport = FeatureSupport.UNKNOWN
    wireless_connectivity: str | None = None
    audio_specifications: str | None = None
    camera_support: str | None = None
    warranty: str | None = None
    release_date: str | None = None
    source_ids: SourceIds
    # Filled by code when two sources disagree: field name -> what was found
    conflicts: dict[str, str] = Field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.brand} {self.model_number or self.name}"

    @property
    def key(self) -> str:
        """Identity used to match products: 'DMH-W4600NEX' == 'dmh w4600nex'."""
        identity = self.model_number or self.name
        return "|".join(
            "".join(c for c in text.lower() if c.isalnum()) for text in (self.brand, identity)
        )


class Development(StrictModel):
    brand: str
    kind: DevelopmentType
    headline: str
    summary: str
    event_date: date | None = None
    source_ids: SourceIds


# --- Agent 4: validation -----------------------------------------------------


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class ClaimCheck(StrictModel):
    """The validator's decision about one claim."""

    verdict: Verdict
    source_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class RejectedClaim(StrictModel):
    """A claim removed because its sources did not support it."""

    claim: str
    brand: str
    reason: str


class Finding(StrictModel):
    """A claim that has been checked against its sources."""

    claim: str
    subject: str | None = None  # the product key, when the claim is about a product
    brand: str | None = None
    confidence: Confidence
    source_ids: SourceIds
    issues: list[str] = Field(default_factory=list)


class ResearchGap(StrictModel):
    """Something important that is missing, and what to search for next."""

    brand: str
    missing: str
    suggested_query: str


# --- Customer sentiment -------------------------------------------------------


class ReviewTheme(StrEnum):
    SOUND = "sound"
    SCREEN = "screen"
    CONNECTIVITY = "connectivity"
    INSTALLATION = "installation"
    RELIABILITY = "reliability"
    USABILITY = "usability"
    FEATURES = "features"
    VALUE = "value"
    OTHER = "other"


class CommentKind(StrEnum):
    PRAISE = "praise"
    COMPLAINT = "complaint"
    REQUEST = "request"


class ReviewComment(StrictModel):
    theme: ReviewTheme
    kind: CommentKind
    summary: str
    quote: str = Field(min_length=1)  # copied from the page, checked by code


class CustomerReview(StrictModel):
    """What one customer wrote."""

    product: str | None = None
    source_id: str
    comments: list[ReviewComment] = Field(min_length=1)


class BrandSentiment(StrictModel):
    brand: str
    reviews: list[CustomerReview] = Field(default_factory=list)


# --- Agent 5: strategy (AI interpretation, not verified fact) ----------------


class Insight(StrictModel):
    statement: str
    rationale: str
    source_ids: list[str] = Field(default_factory=list)
    search_terms: list[str] = Field(default_factory=list)  # used to look for counter-evidence
    review_note: str | None = None  # why the reviewer doubts this point


class Recommendation(Insight):
    priority: Literal["high", "medium", "low"]


class PointVerdict(StrEnum):
    HOLDS = "holds"
    WEAK = "weak"
    CONTRADICTED = "contradicted"


class RejectedPoint(StrictModel):
    """A strategy point removed because the collected pages contradict it."""

    section: str
    statement: str
    reason: str
    source_ids: list[str] = Field(default_factory=list)


class SwotAnalysis(StrictModel):
    strengths: list[Insight] = Field(default_factory=list)
    weaknesses: list[Insight] = Field(default_factory=list)
    opportunities: list[Insight] = Field(default_factory=list)
    threats: list[Insight] = Field(default_factory=list)


class StrategyAnalysis(StrictModel):
    brand_comparison: str
    pricing_analysis: str
    positioning_analysis: str
    competitive_advantages: list[Insight] = Field(default_factory=list)
    feature_gaps: list[Insight] = Field(default_factory=list)
    innovation_opportunities: list[Insight] = Field(default_factory=list)
    competitive_threats: list[Insight] = Field(default_factory=list)
    swot: SwotAnalysis
    recommendations: list[Recommendation] = Field(default_factory=list)
    # Filled by the strategy review. text_notes: field name -> concern
    rejected: list[RejectedPoint] = Field(default_factory=list)
    text_notes: dict[str, str] = Field(default_factory=dict)


# --- Workflow tracking and final output -------------------------------------


class PlannedQuery(StrictModel):
    """One search. "official" searches only the brand's own website."""

    text: str = Field(min_length=1)
    kind: Literal["official", "web", "news"]


class QueryPlan(StrictModel):
    """Searches to run. Brand queries contain {brand} and are reused for each brand."""

    discovery_queries: list[str] = Field(min_length=1)
    brand_queries: list[PlannedQuery] = Field(min_length=1)


class ResearchTask(StrictModel):
    """One unit of work handed to a research worker."""

    brand: str
    queries: list[PlannedQuery] = Field(min_length=1)
    official_domain: str | None = None
    is_retry: bool = False


class AgentEvent(StrictModel):
    """One real entry for the Agent Activity view."""

    agent: str
    status: AgentStatus
    message: str = ""
    brand: str | None = None
    search_calls: int = Field(default=0, ge=0)
    at: datetime = Field(default_factory=utc_now)


class WorkflowError(StrictModel):
    agent: str
    message: str
    brand: str | None = None
    at: datetime = Field(default_factory=utc_now)


class RunUsage(StrictModel):
    """What a run really used, as reported by OpenRouter."""

    model: str
    llm_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    seconds: float = Field(ge=0)


class FinalReport(StrictModel):
    research_id: str
    mode: Literal["live", "demo"]
    request: ResearchRequest
    generated_at: datetime = Field(default_factory=utc_now)
    competitors: list[Competitor] = Field(default_factory=list)
    profiles: list[CompanyProfile] = Field(default_factory=list)
    products: list[Product] = Field(default_factory=list)
    developments: list[Development] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    strategy: StrategyAnalysis | None = None
    sources: dict[str, Source] = Field(default_factory=dict)
    rejected: list[RejectedClaim] = Field(default_factory=list)
    retry_rounds: int = Field(default=0, ge=0)
    unresolved_gaps: list[ResearchGap] = Field(default_factory=list)
    errors: list[WorkflowError] = Field(default_factory=list)
    events: list[AgentEvent] = Field(default_factory=list)
    sentiment: list[BrandSentiment] | None = None  # None: not analysed
    usage: RunUsage | None = None  # None in reports saved before it was recorded
