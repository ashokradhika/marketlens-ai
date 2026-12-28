"""Scores how trustworthy and complete a report is.

Everything is calculated by code from the saved report, so scoring is free and gives
the same answer every time. There is no overall grade on purpose: one number would
hide which part is weak.
"""

from dataclasses import dataclass
from statistics import mean

from agents.common import contains_amount, domain_of, mentions
from models.schemas import (
    AgentStatus,
    Confidence,
    FeatureSupport,
    FinalReport,
    Product,
    StrategyAnalysis,
)
from services.product_specs import has_screens, impedance, rms_watts, size_inches

GOOD, FAIR = 80, 50
REVIEW_AGENT = "Strategy Review"
SPECIFICATIONS = (
    "screen_size_inches", "display_type", "apple_carplay", "android_auto", "bluetooth",
    "gps_navigation", "wireless_connectivity", "audio_specifications", "camera_support",
    "warranty",
)  # fmt: skip
ENOUGH_SPECIFICATIONS = 3
ENOUGH_PRODUCTS = 3


@dataclass(frozen=True)
class Metric:
    name: str
    score: int | None  # 0 to 100, or None when it cannot be measured
    detail: str
    meaning: str

    @property
    def rating(self) -> str:
        if self.score is None:
            return "Not measured"
        return "Good" if self.score >= GOOD else "Fair" if self.score >= FAIR else "Poor"


def score_report(report: FinalReport) -> list[Metric]:
    return [
        _competitors(report),
        _completeness(report),
        _citations(report),
        _traceable(report),
        _strong_evidence(report),
        _news(report),
        _strategy(report),
        _steps(report),
    ]


def _share(name: str, passed: int, total: int, unit: str, meaning: str) -> Metric:
    if not total:
        return Metric(name, None, f"No {unit}", meaning)
    # Round down, so 100 always means every single one.
    return Metric(name, passed * 100 // total, f"{passed} of {total} {unit}", meaning)


def _competitors(report: FinalReport) -> Metric:
    confirmed = 0
    for c in report.competitors:
        pages = [report.sources[i] for i in c.source_ids if i in report.sources]
        confirmed += len({domain_of(p.url) for p in pages}) >= 2
    metric = _share(
        "Competitor relevance",
        min(confirmed, report.request.competitor_count),
        report.request.competitor_count,
        "requested competitors confirmed by two or more websites",
        "Were enough competitors found, and does more than one website back each choice?",
    )
    if not report.competitors:
        return metric
    average = round(mean(c.relevance_score for c in report.competitors))
    detail = f"{metric.detail}. Average relevance {average} of 100 (AI estimate)"
    return Metric(metric.name, metric.score, detail, metric.meaning)


def _completeness(report: FinalReport) -> Metric:
    names = [report.request.company, *(c.name for c in report.competitors)]
    profiles = {p.brand: p for p in report.profiles}
    checks = []
    for name in names:
        profile = profiles.get(name)
        checks.append(bool(profile and profile.market_positioning))
        checks.append(sum(p.brand == name for p in report.products) >= ENOUGH_PRODUCTS)
    screens = has_screens(report.products)
    for p in report.products:
        checks += [
            bool(p.prices),
            bool(p.model_number),
            _known(p, screens) >= ENOUGH_SPECIFICATIONS,
        ]
    return _share(
        "Research completeness",
        sum(checks),
        len(checks) if report.products else 0,
        "expected details found",
        "Does each brand have a positioning and three products, and each product a price, "
        "a model number and three specifications?",
    )


def _known(product: Product, screens: bool) -> int:
    values = [getattr(product, name) for name in SPECIFICATIONS if name != "screen_size_inches"]
    values.append(size_inches(product, screens))
    if not screens:  # a subwoofer cannot have CarPlay, but it has power and impedance
        values += [rms_watts(product), impedance(product)]
    return sum(v is not None and v is not FeatureSupport.UNKNOWN for v in values)


def _citations(report: FinalReport) -> Metric:
    items = [*report.competitors, *report.profiles, *report.products, *report.developments]
    items += [price for p in report.products for price in p.prices]
    items += [*report.findings, *strategy_points(report.strategy)]
    cited = sum(
        bool(i.source_ids) and all(s in report.sources for s in i.source_ids) for i in items
    )
    return _share(
        "Citation coverage", cited, len(items), "items cite a collected page",
        "Can every fact and strategy point be followed back to a page?",
    )  # fmt: skip


def _traceable(report: FinalReport) -> Metric:
    checks = []
    for p in report.products:
        if p.model_number:
            pages = [report.sources[i] for i in p.source_ids if i in report.sources]
            checks.append(any(mentions(page, p.model_number) for page in pages))
        for price in p.prices:
            pages = [report.sources[i] for i in price.source_ids if i in report.sources]
            checks.append(any(contains_amount(page, price.amount) for page in pages))
    return _share(
        "Evidence accuracy", sum(checks), len(checks),
        "model numbers and prices appear on the page they cite",
        "Is the exact model number or price written on the cited page? This spots invented "
        "values, but not old pages or a wrong price type.",
    )  # fmt: skip


def _strong_evidence(report: FinalReport) -> Metric:
    strong = sum(f.confidence is not Confidence.LOW for f in report.findings)
    return _share(
        "Evidence strength", strong, len(report.findings),
        "findings have high or medium confidence",
        "How much rests on clear evidence instead of weak or unchecked claims?",
    )  # fmt: skip


def _news(report: FinalReport) -> Metric:
    today = report.generated_at.date()
    recent = sum(
        d.event_date is not None and 0 <= (today - d.event_date).days <= report.request.news_days
        for d in report.developments
    )
    return _share(
        "News freshness", recent, len(report.developments),
        f"news items are dated within {report.request.news_days} days",
        "Is the news dated and inside the selected timeframe? Undated news counts as not fresh.",
    )  # fmt: skip


def strategy_points(strategy: StrategyAnalysis | None) -> list:
    if strategy is None:
        return []
    swot = strategy.swot
    return [
        *strategy.competitive_advantages, *strategy.feature_gaps,
        *strategy.innovation_opportunities, *strategy.competitive_threats,
        *swot.strengths, *swot.weaknesses, *swot.opportunities, *swot.threats,
        *strategy.recommendations,
    ]  # fmt: skip


def _strategy(report: FinalReport) -> Metric:
    name = "Strategy reliability"
    meaning = (
        "How many of the AI's strategy points passed the review without a concern? Removed "
        "points count against it, because they show how often the AI was wrong."
    )
    points = strategy_points(report.strategy)
    if not any(e.agent == REVIEW_AGENT for e in report.events):
        return Metric(name, None, "The strategy was not reviewed", meaning)
    total = len(points) + (len(report.strategy.rejected) if report.strategy else 0)
    return _share(
        name, sum(p.review_note is None for p in points), total,
        "strategy points passed without a concern", meaning,
    )  # fmt: skip


def _steps(report: FinalReport) -> Metric:
    completed = sum(e.status is AgentStatus.COMPLETED for e in report.events)
    metric = _share(
        "Workflow reliability", completed, len(report.events), "agent steps completed",
        "Did every step work, with AI answers in the required format?",
    )  # fmt: skip
    if report.errors:
        detail = f"{metric.detail}, {len(report.errors)} errors recorded"
        return Metric(metric.name, metric.score, detail, metric.meaning)
    return metric


def usage_summary(report: FinalReport) -> dict[str, str]:
    """Time and cost, as text. Older reports did not record all of it."""
    usage = report.usage
    searches = sum(e.search_calls for e in report.events)
    unknown = "Not recorded"
    if usage is None:
        return {
            "Run time": unknown,
            "AI cost": unknown,
            "AI calls": unknown,
            "Search calls": str(searches) if report.events else unknown,
        }
    minutes, seconds = divmod(round(usage.seconds), 60)
    return {
        "Run time": f"{minutes} min {seconds} s",
        "AI cost": unknown if usage.cost_usd is None else f"${usage.cost_usd:.3f}",
        "AI calls": str(usage.llm_calls),
        "Search calls": str(searches),
    }
