"""Turns a FinalReport into Markdown, and saves it to disk."""

import re
from collections import Counter
from pathlib import Path

from models.schemas import (
    CommentKind,
    FeatureSupport,
    FinalReport,
    Insight,
    PricePoint,
    Product,
    RejectedPoint,
    Source,
    StrategyAnalysis,
    display,
)
from services.quality_service import score_report, usage_summary
from services.product_specs import (
    has_screens,
    impedance,
    rms_watts,
    size_inches,
    spec_conflicts,
)
from services.sentiment_service import CAUTION, sample_note, top_themes, websites

KIND_TITLES = {
    CommentKind.PRAISE: "Praised",
    CommentKind.COMPLAINT: "Complaints",
    CommentKind.REQUEST: "Requested improvements",
}
MAX_QUOTES = 5
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def to_markdown(report: FinalReport) -> str:
    cited = _number_cited_sources(report)

    def cite(source_ids: list[str]) -> str:
        return " ".join(f"[{cited[i]}]" for i in source_ids if i in cited)

    request = report.request
    lines = [
        f"# Competitive intelligence: {_clean(request.company)}",
        "",
        *(["> **DEMO DATA: every brand, product, price and link here is fictional.**", ""]
          if report.mode == "demo" else []),
        f"- **Category:** {_clean(request.category)}",
        f"- **Market:** {_clean(request.geography)}",
        f"- **News range:** last {request.news_days} days",
        f"- **Generated:** {report.generated_at:%Y-%m-%d %H:%M} UTC ({report.mode} mode)",
        f"- **Coverage:** {len(report.competitors)} competitors, {len(report.products)} products, "
        f"{len(report.sources)} sources reviewed",
        f"- **Evidence check:** {_confidence_summary(report)}, {len(report.rejected)} claims "
        f"rejected, {report.retry_rounds} extra research rounds",
        "",
        "> Facts were extracted and checked by AI against the cited pages. Search results can",
        "> show older copies of a page, so confirm prices with the seller before using them.",
        "",
        "## Competitors",
        "",
    ]
    if report.competitors:
        lines += [
            "Relevance is a calculated estimate from 0 to 100, not market share.",
            "",
            "| Rank | Competitor | Relevance | Website | Why selected | Sources |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for rank, c in enumerate(report.competitors, start=1):
            lines.append(
                f"| {rank} | {_clean(c.name)} | {c.relevance_score} | "
                f"{display(c.official_website)} | {_clean(c.reason)} | {cite(c.source_ids)} |"
            )
    else:
        lines.append("No competitors could be identified. See Issues below.")

    lines += ["", "## Brand profiles", ""]
    for p in report.profiles:
        lines += [
            f"### {_clean(p.brand)} {cite(p.source_ids)}",
            "",
            f"- **Overview:** {_clean(display(p.overview))}",
            f"- **Target customers:** {_clean(display(p.target_customers))}",
            f"- **Positioning:** {_clean(display(p.market_positioning))}",
            f"- **Differentiators:** {_clean(display('; '.join(p.key_differentiators)))}",
            "",
        ]
    if not report.profiles:
        lines += ["Not available", ""]

    lines += ["## Products", ""]
    if report.products:
        screens = has_screens(report.products)
        lines += [
            "Evidence shows how many facts about the product have high, medium or low confidence.",
            "",
            f"| Brand | Product | Model | Prices | "
            f"{'Screen | CarPlay | Android Auto' if screens else 'Size | Power (RMS) | Impedance'} "
            "| Evidence | Sources |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines += [_product_row(p, cite, _evidence(p, report), screens) for p in report.products]
        disputed = [
            f"- {_clean(p.label)}: {name.replace('_', ' ')} {_clean(text)}"
            for p in report.products
            for name, text in (
                p.conflicts | ({} if screens else spec_conflicts(p, report.sources))
            ).items()
        ]
        if disputed:
            lines += ["", "**Sources disagree. Check the maker's specifications:**", "", *disputed]
    else:
        lines.append("Not available")

    lines += ["", "## Recent developments", ""]
    for d in sorted(report.developments, key=lambda d: str(d.event_date or ""), reverse=True):
        date = d.event_date or "Date not available"
        lines.append(
            f"- **{date}, {_clean(d.brand)}:** {_clean(d.headline)}. "
            f"{_clean(d.summary)} {cite(d.source_ids)}"
        )
    if not report.developments:
        lines.append("No developments were found in the selected date range.")

    lines += _sentiment_section(report, cite)
    lines += _strategy_section(report.strategy, cite)

    concerns = [f for f in report.findings if f.issues]
    if concerns or report.rejected:
        lines += ["", "## Evidence concerns", ""]
        lines += [
            f"- {_clean(f.claim)} ({f.confidence.value} confidence): "
            f"{_clean('; '.join(f.issues))} {cite(f.source_ids)}"
            for f in concerns
        ]
        lines += [f"- Rejected: {_clean(r.claim)}. {_clean(r.reason)}" for r in report.rejected]

    if report.unresolved_gaps:
        lines += ["", "## Still missing", ""]
        lines += [f"- {_clean(g.brand)}: {_clean(g.missing)}" for g in report.unresolved_gaps]

    if report.errors:
        lines += ["", "## Issues during research", ""]
        for e in report.errors:
            brand = f" ({_clean(e.brand)})" if e.brand else ""
            lines.append(f"- {_clean(e.agent)}{brand}: {_clean(e.message)}")

    lines += [
        "",
        "## Report quality",
        "",
        "Calculated from this report. 80 or more is good, 50 to 79 fair, below 50 poor.",
        "",
        "| Measure | Score | Rating | Detail |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {m.name} | {display(m.score)} | {m.rating} | {_clean(m.detail)} |"
        for m in score_report(report)
    ]
    lines += ["", ", ".join(f"{k}: {v}" for k, v in usage_summary(report).items())]

    lines += ["", "## Sources", ""]
    lines += [
        f"{number}. {_link(report.sources[source_id])}" for source_id, number in cited.items()
    ]
    return "\n".join(lines) + "\n"


def save_report(report: FinalReport, folder: Path = REPORTS_DIR) -> tuple[Path, Path]:
    """Write the report as Markdown and JSON. Returns both paths."""
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{report.generated_at:%Y%m%d-%H%M%S}-{report.research_id[:8]}"
    markdown_path, json_path = folder / f"{base}.md", folder / f"{base}.json"
    markdown_path.write_text(to_markdown(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return markdown_path, json_path


def _number_cited_sources(report: FinalReport) -> dict[str, int]:
    """Number sources 1, 2, 3... in the order the report first uses them."""
    items = [*report.competitors, *report.profiles]
    for product in report.products:
        items += [product, *product.prices]
    items += [*report.developments, *_all_insights(report.strategy), *report.findings]
    used = dict.fromkeys(i for item in items for i in item.source_ids if i in report.sources)
    reviews = [r for s in report.sentiment or [] for r in s.reviews]
    used |= dict.fromkeys(r.source_id for r in reviews if r.source_id in report.sources)
    return {source_id: number for number, source_id in enumerate(used, start=1)}


def _confidence_summary(report: FinalReport) -> str:
    counts = Counter(f.confidence.value for f in report.findings)
    levels = ", ".join(f"{counts[level]} {level}" for level in ("high", "medium", "low"))
    return f"{len(report.findings)} findings ({levels} confidence)"


def _evidence(product: Product, report: FinalReport) -> str:
    counts = Counter(f.confidence.value for f in report.findings if f.subject == product.key)
    parts = [f"{counts[level]} {level}" for level in ("high", "medium", "low") if counts[level]]
    return ", ".join(parts) or "Not checked"


def _all_insights(strategy: StrategyAnalysis | None) -> list[Insight | RejectedPoint]:
    if strategy is None:
        return []
    swot = strategy.swot
    return [
        *strategy.competitive_advantages,
        *strategy.feature_gaps,
        *strategy.innovation_opportunities,
        *strategy.competitive_threats,
        *swot.strengths,
        *swot.weaknesses,
        *swot.opportunities,
        *swot.threats,
        *strategy.recommendations,
        *strategy.rejected,
    ]


def _sentiment_section(report: FinalReport, cite) -> list[str]:
    if report.sentiment is None:
        return []
    lines = ["", "## Customer reviews", "", f"> {CAUTION}", ""]
    for item in report.sentiment:
        sites = ", ".join(websites(item, report))
        lines += [
            f"### {_clean(item.brand)}",
            "",
            f"{len(item.reviews)} reviews{f' from {sites}' if sites else ''}. {sample_note(item)}.",
            "",
        ]
        for kind, title in KIND_TITLES.items():
            if themes := top_themes(item, kind):
                lines.append(f"- **{title}:** {themes}")
        examples = [
            (comment, review) for review in item.reviews for comment in review.comments
            if comment.kind is not CommentKind.PRAISE
        ][:MAX_QUOTES]  # fmt: skip
        lines += [
            f'- {c.kind.value.capitalize()}, {c.theme.value}: "{_clean(c.quote)}" '
            f"{cite([r.source_id])}"
            for c, r in examples
        ]
        lines.append("")
    return lines


def _strategy_section(strategy: StrategyAnalysis | None, cite) -> list[str]:
    lines = ["", "## Strategy (AI interpretation)", ""]
    if strategy is None:
        return [*lines, "Not available"]
    lines += [
        "> This section is AI-generated opinion based on the findings, not verified fact.",
        "> The sources listed are the evidence each point was based on.",
        "",
        f"**Brand comparison:** {_clean(strategy.brand_comparison)}"
        f"{_note(strategy.text_notes.get('brand_comparison'))}",
        "",
        f"**Pricing:** {_clean(strategy.pricing_analysis)}"
        f"{_note(strategy.text_notes.get('pricing_analysis'))}",
        "",
        f"**Positioning:** {_clean(strategy.positioning_analysis)}"
        f"{_note(strategy.text_notes.get('positioning_analysis'))}",
    ]
    sections = {
        "Competitive advantages": strategy.competitive_advantages,
        "Feature gaps": strategy.feature_gaps,
        "Innovation opportunities": strategy.innovation_opportunities,
        "Competitive threats": strategy.competitive_threats,
        "SWOT: strengths": strategy.swot.strengths,
        "SWOT: weaknesses": strategy.swot.weaknesses,
        "SWOT: opportunities": strategy.swot.opportunities,
        "SWOT: threats": strategy.swot.threats,
    }
    for title, insights in sections.items():
        lines += ["", f"### {title}", ""]
        lines += [
            f"- **{_clean(i.statement)}** {_clean(i.rationale)} {cite(i.source_ids)}"
            f"{_note(i.review_note)}"
            for i in insights
        ] or ["- Nothing the evidence could support."]
    lines += ["", "### Recommendations", ""]
    lines += [
        f"{n}. **{_clean(r.statement)}** ({r.priority} priority) {_clean(r.rationale)} "
        f"{cite(r.source_ids)}{_note(r.review_note)}"
        for n, r in enumerate(strategy.recommendations, start=1)
    ] or ["Nothing the evidence could support."]
    if strategy.rejected:
        lines += ["", "### Removed by the strategy review", ""]
        lines += [
            f"- {r.section}: {_clean(r.statement)} **Why:** {_clean(r.reason)} "
            f"{cite(r.source_ids)}"
            for r in strategy.rejected
        ]
    return lines


def _note(text: str | None) -> str:
    return f" *Reviewer's note: {_clean(text)}*" if text else ""


def _product_row(p: Product, cite, evidence: str, screens: bool) -> str:
    prices = "; ".join(f"{_price(price)} {cite(price.source_ids)}" for price in p.prices)
    inches = size_inches(p, screens)
    size = f"{inches:g} in" if inches else None
    if screens:
        details = [_feature(p.apple_carplay), _feature(p.android_auto)]
    else:
        watts = rms_watts(p)
        details = [display(f"{watts:,.0f} W" if watts else None), display(impedance(p))]
    cells = [
        _clean(p.brand),
        _clean(p.name),
        _clean(display(p.model_number)),
        display(prices),
        display(size),
        *details,
        evidence,
        cite(p.source_ids),
    ]
    return f"| {' | '.join(cells)} |"


def _price(price: PricePoint) -> str:
    label = "MSRP" if price.price_type == "msrp" else price.price_type.value
    seller = f", {_clean(price.retailer)}" if price.retailer else ""
    return f"{price.currency} {price.amount:,.2f} ({label}{seller})"


def _feature(value: FeatureSupport) -> str:
    return display(None if value is FeatureSupport.UNKNOWN else value.value.capitalize())


def _clean(text: str) -> str:
    """Web text is untrusted: stop it adding table cells, links, images or HTML."""
    text = " ".join(text.split())
    return re.sub(r"([\\|\[\]<>`*_#])", r"\\\1", text)


def _link(source: Source) -> str:
    url = source.url.replace("<", "%3C").replace(">", "%3E").replace(" ", "%20")
    date = f", {source.published_date}" if source.published_date else ""
    return f"[{_clean(source.title)}](<{url}>) ({source.source_type.value.replace('_', ' ')}{date})"
