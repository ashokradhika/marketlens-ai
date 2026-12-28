"""Draws each part of the dashboard. The numbers come from dashboard/data.py."""

import sqlite3

import pandas as pd
import streamlit as st

from dashboard import data
from dashboard.data import money, safe, source_links
from models.schemas import (
    CommentKind,
    Confidence,
    FinalReport,
    Insight,
    ReviewComment,
    display,
)
from services import history_service, report_service
from services.quality_service import score_report, usage_summary
from services.sentiment_service import (
    CAUTION,
    ProductReviews,
    reviews_by_product,
    sample_note,
    websites,
)

AI_NOTE = "AI-generated opinion based on the findings, not verified fact. Have a person review it."
MISSING = "Not available"
TOP_THEMES = 3  # themes shown for each product before "Show more"

# Color, shape and size of each price type. Shape makes the chart work without
# color. Larger marks are drawn first, so equal prices stay visible inside them.
PRICE_MARKS = {
    "Crossed-out price": ("#8A94A6", "emptyCircle", 20),
    "List price (MSRP)": ("#257DE0", "diamond", 18),
    "Retail price": ("#00B894", "circle", 9),
    "Sale price": ("#F47230", "triangle", 10),
}
CONFIDENCE_BADGES = {
    Confidence.HIGH: ":green-badge[High confidence]",
    Confidence.MEDIUM: ":orange-badge[Medium confidence]",
    Confidence.LOW: ":red-badge[Low confidence]",
}


def summary(report: FinalReport) -> None:
    with st.grid(min_column_width=170):
        st.metric("Competitors", len(report.competitors), border=True)
        st.metric("Products analyzed", len(report.products), border=True)
        st.metric("Sources reviewed", len(report.sources), border=True)
        st.metric(
            "Verified findings",
            data.verified_count(report),
            border=True,
            help="Facts with high or medium confidence. "
            f"{len(report.findings)} facts were checked in total.",
        )
        st.metric(
            "Researched",
            f"{report.generated_at:%b} {report.generated_at.day}",
            border=True,
            help=f"{report.generated_at:%Y-%m-%d %H:%M} UTC",
        )


def overview(report: FinalReport) -> None:
    if report.strategy:
        st.subheader("Key message")
        st.markdown(safe(report.strategy.brand_comparison))
        _review_note(report.strategy.text_notes.get("brand_comparison"))
        top = _by_priority(report)[:1]
        if top:
            st.markdown(f"**First recommendation:** {safe(top[0].statement)}")
            _review_note(top[0].review_note)
        st.caption(AI_NOTE)

    st.subheader("Brands")
    st.caption(
        "Relevance is a calculated estimate from 0 to 100 of how directly a brand competes. "
        "It is not market share."
    )
    profiles = {p.brand: p for p in report.profiles}
    competitors = {c.name: c for c in report.competitors}
    with st.grid(min_column_width=340):
        for brand in data.brands(report):
            profile, competitor = profiles.get(brand), competitors.get(brand)
            with st.container(border=True, height="stretch"):
                st.markdown(f"#### {safe(brand)}")
                if competitor:
                    st.progress(
                        competitor.relevance_score / 100,
                        text=f"Relevance {competitor.relevance_score} of 100",
                    )
                    st.markdown(f"**Why selected:** {safe(competitor.reason)}")
                elif brand == report.request.company:
                    st.markdown(":blue-badge[Main brand]")
                if profile:
                    st.markdown(
                        f"**Positioning:** {safe(display(profile.market_positioning))}\n\n"
                        f"**Target customers:** {safe(display(profile.target_customers))}\n\n"
                        f"**Differentiators:** "
                        f"{safe(display('; '.join(profile.key_differentiators)))}"
                    )
                else:
                    st.markdown("Company profile not available")
                ids = (competitor.source_ids if competitor else []) + (
                    profile.source_ids if profile else []
                )
                st.caption(
                    f"Evidence: {data.brand_confidence(brand, report)}  \n"
                    f"Sources: {source_links(ids, report) or MISSING}"
                )


def products(report: FinalReport) -> None:
    table = data.product_table(report)
    if table.empty:
        st.info("No products were found in this research.")
        return
    st.subheader("Side-by-side comparison")
    labels = {p.key: p.label for p in report.products}
    keys = st.multiselect(
        "Products to compare (up to 5)",
        list(labels),
        default=data.default_comparison(report)[:5],
        format_func=labels.get,
        max_selections=5,
        key=f"compare{report.research_id}",
    )
    if keys:
        st.caption(
            "Starts with one product per brand, chosen for similar prices where prices are known. "
            f'"{MISSING}" means the research could not confirm it, not that the product lacks it.'
        )
        st.table(
            data.comparison_grid(report, keys),
            hide_index=True,
            alt="Chosen products side by side, with one feature per row",
        )
    else:
        st.info("Choose at least one product to compare.")

    st.subheader("All products")
    if (disputed := table[table["Conflicts"].notna()]).size:
        names = ", ".join(f"{b} {m}" for b, m in zip(disputed["Brand"], disputed["Model"]))
        st.warning(
            f"**Sources disagree about {_count(len(disputed), 'product')}:** {safe(names)}. "
            "See the Conflicts column, and check the maker's specifications before relying on them.",
            icon=":material/compare_arrows:",
        )
    options = data.brands(report)
    chosen = st.pills(
        "Brands", options, selection_mode="multi", default=options, key=f"b{report.research_id}"
    )
    table = table[table["Brand"].isin(chosen)].dropna(axis="columns", how="all")
    st.caption(
        f"{len(table)} products. Select a column heading to sort. "
        "Evidence counts how many facts about each product have each confidence level."
    )
    price = _price_column(report)
    st.dataframe(
        table,
        hide_index=True,
        placeholder=MISSING,
        column_config={
            "Brand": st.column_config.TextColumn(pinned=True),
            "Model": st.column_config.TextColumn(pinned=True),
            "Lowest store price": price,
            "List price": price,
            "Name": st.column_config.TextColumn(width="medium"),
            "Conflicts": st.column_config.TextColumn(width="large"),
            "Screen": st.column_config.NumberColumn("Screen (inches)", format="%.1f"),
            "Size": st.column_config.NumberColumn("Size (inches)", format="%.1f"),
            "Power": st.column_config.NumberColumn(
                "Power (W RMS)",
                format="%.0f",
                help="Continuous power, also called nominal. Peak and max power are not used. "
                "If a source gives a range, this is the upper value.",
            ),
            "Source": st.column_config.LinkColumn(display_text="Open page"),
        },
        alt="Products compared by price, screen size and features",
    )


def pricing(report: FinalReport) -> None:
    prices = data.price_table(report)
    if prices.empty:
        st.info("No prices were found in this research.")
        return
    currency = data.main_currency(report)
    st.caption(
        f"Prices in {currency} as seen on the collected pages. "
        "Pages can be out of date, so confirm with the seller."
    )
    if hidden := data.other_currency_count(report):
        st.caption(f"{hidden} prices in other currencies are left out of this tab.")

    st.subheader("Price by product")
    _price_chart(prices, currency)
    with st.expander("See every price with its seller and source"):
        st.dataframe(
            prices,
            hide_index=True,
            placeholder=MISSING,
            column_config={
                "Price": _price_column(report),
                "Source": st.column_config.LinkColumn(display_text="Open page"),
            },
            alt="Every price found, with seller and source page",
        )

    st.subheader("Price segments")
    _, limits = data.segments(report)
    if limits:
        low, high = (safe(money(x, currency)) for x in limits)
        st.caption(
            f"Entry-level is up to {low}, mid-range up to {high}, and premium above that. The "
            "limits split the products found here into three similar groups, using list price "
            "where known. Products in one segment can still differ in features."
        )
        st.dataframe(
            data.segment_table(report),
            hide_index=True,
            height="content",
            placeholder="–",
            column_config={
                "Median price": _price_column(report),
                "Versus main brand": st.column_config.NumberColumn(
                    f"Versus {report.request.company}", format="%+.2f"
                ),
            },
            alt="Median price of each brand in each price segment",
        )
    else:
        st.info("At least three products with different prices are needed to form segments.")

    st.subheader("Manufacturer and store prices")
    comparison = data.list_versus_store(report)
    if comparison.empty:
        st.info("No product has both a manufacturer's list price and a store price.")
    else:
        st.dataframe(
            comparison,
            hide_index=True,
            column_config={
                "List price": _price_column(report),
                "Lowest store price": _price_column(report),
                "Difference": st.column_config.NumberColumn(format="%+.2f"),
                "Difference %": st.column_config.NumberColumn(format="%+.0f%%"),
            },
            alt="List price compared with the lowest store price for each product",
        )


def _price_column(report: FinalReport):
    dollars = data.main_currency(report) == "USD"
    return st.column_config.NumberColumn(format="dollar" if dollars else "%.2f", width=130)


def _price_chart(prices: pd.DataFrame, currency: str) -> None:
    order = list(dict.fromkeys(prices["Product"]))
    shown = prices[["Product", "Price", "Type"]].copy()
    shown["Amount"] = [money(amount, currency) for amount in prices["Price"]]
    shown["Seller"] = prices["Seller"].fillna("Seller not available")
    kinds = [kind for kind in PRICE_MARKS if kind in set(shown["Type"])]
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "grid": {"top": 40, "left": 8, "right": 24, "bottom": 32, "containLabel": True},
            # richText draws the tooltip as text, so names from web pages cannot act as HTML
            "tooltip": {
                "trigger": "item",
                "renderMode": "richText",
                "formatter": "{@Product}\n{a}: {@Amount}\n{@Seller}",
            },
            "dataset": [
                {"source": shown},
                *(
                    {"transform": {"type": "filter", "config": {"dimension": "Type", "=": kind}}}
                    for kind in kinds
                ),
            ],
            "xAxis": {
                "type": "value",
                "name": f"Price ({currency})",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": {
                "type": "category",
                "data": order,
                "inverse": True,
                "splitLine": {"show": True},
            },
            "series": [
                {
                    "type": "scatter",
                    "name": kind,
                    "datasetIndex": number,
                    "encode": {"x": "Price", "y": "Product"},
                    "symbol": PRICE_MARKS[kind][1],
                    "symbolSize": PRICE_MARKS[kind][2],
                    "itemStyle": {"color": PRICE_MARKS[kind][0], "opacity": 1},
                }
                for number, kind in enumerate(kinds, start=1)
            ],
        },
        height=110 + 26 * len(order),
        alt=f"Prices of {len(order)} products, from {money(prices['Price'].min(), currency)} "
        f"to {money(prices['Price'].max(), currency)}",
    )


def features(report: FinalReport) -> None:
    matrix = data.feature_matrix(report)
    if matrix.empty:
        st.info(
            "This table compares car receiver features, such as CarPlay and GPS. "
            "None were found for these products. See the Products tab for their details."
        )
    else:
        st.caption(
            "✓ at least one model has the feature. ✗ every model is confirmed to lack it. "
            "? no model is confirmed to have it, and some could not be checked. "
            "Only the products found in this research are counted."
        )
        st.table(matrix, hide_index=True, alt="Features offered by each brand")
    if report.strategy:
        st.subheader("Feature gaps")
        st.caption(AI_NOTE)
        _insights(report.strategy.feature_gaps, report)


def news(report: FinalReport) -> None:
    st.caption(f"News from the {report.request.news_days} days before the research date.")
    if not report.developments:
        st.info("No news was found in the selected timeframe.")
    for item in sorted(report.developments, key=lambda d: str(d.event_date or ""), reverse=True):
        with st.container(border=True):
            when = item.event_date.isoformat() if item.event_date else "Date not available"
            kind = item.kind.value.replace("_", " ").capitalize()
            st.markdown(f"**{safe(item.headline)}**")
            st.caption(f"{when} · {safe(item.brand)} · {kind}")
            st.markdown(safe(item.summary))
            st.caption(f"Sources: {source_links(item.source_ids, report)}")


def customers(report: FinalReport) -> None:
    if report.sentiment is None:
        st.info("Customer reviews were not part of this research.")
        return
    st.warning(CAUTION, icon=":material/group:")
    with_reviews = {item.brand: item for item in report.sentiment if item.reviews}
    if not with_reviews:
        st.info("No customer reviews were found.")
        return
    brand = st.segmented_control(
        "Brand",
        list(with_reviews),
        default=next(iter(with_reviews)),
        required=True,
        key=f"r{report.research_id}",
    )
    item = with_reviews[brand]
    products = reviews_by_product(item)
    st.caption(
        f"{_count(len(item.reviews), 'review')} from {', '.join(websites(item, report))}. "
        f"{sample_note(item)}. The most reviewed product comes first."
    )
    for product in products:
        _product_reviews(product, report)

    st.subheader("Compare brands")
    st.caption("Numbers in brackets count customers who mentioned the theme.")
    st.dataframe(
        data.sentiment_table(report),
        hide_index=True,
        placeholder="–",
        height="content",
        alt="Number of reviews and main themes for each brand",
    )
    with st.expander(f"All {safe(brand)} comments in one sortable table"):
        st.dataframe(
            data.comment_table(item, report),
            hide_index=True,
            placeholder="Not stated",
            column_config={
                "Point": st.column_config.TextColumn(width="medium"),
                "Customer's words": st.column_config.TextColumn(width="large"),
                "Source": st.column_config.LinkColumn(display_text="Open page"),
            },
            alt=f"Customer comments about {brand} with quotes and sources",
        )


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _product_reviews(product: ProductReviews, report: FinalReport) -> None:
    """One card: praise on the left, complaints on the right, requests below."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(safe(product.product or "Product not stated"), anchor=False)
            st.caption(_count(len(product.reviews), "review"), width="content")
        left, right = st.columns(2, gap="large")
        with left:
            _comments(product, CommentKind.PRAISE, ":green[:material/thumb_up:] Praise", report)
        with right:
            _comments(
                product, CommentKind.COMPLAINT, ":orange[:material/thumb_down:] Complaints", report
            )
        if product.customers(CommentKind.REQUEST):
            _comments(product, CommentKind.REQUEST, ":material/lightbulb: Requests", report)


def _comments(
    product: ProductReviews, kind: CommentKind, title: str, report: FinalReport
) -> None:
    """The top themes with one example each. The rest opens on request."""
    themes = product.themes(kind)
    if not themes:
        st.markdown(f"**{title}**")
        st.caption("None in these reviews")
        return
    st.markdown(f"**{title}** · {_count(product.customers(kind), 'customer')}")
    for group in themes[:TOP_THEMES]:
        _comment(group.comments[0], report, f"**{group.theme.value.capitalize()} ({group.customers})**: ")
    rest = [(g, c) for n, g in enumerate(themes) for c in g.comments[1 if n < TOP_THEMES else 0 :]]
    if rest:
        with st.expander(f"Show {len(rest)} more"):
            for group, comment in rest:
                _comment(comment, report, f"**{group.theme.value.capitalize()}**: ")


def _comment(item: tuple[ReviewComment, str], report: FinalReport, start: str) -> None:
    comment, source_id = item
    st.markdown(
        f"{start}{safe(comment.summary)}  \n"
        f":small[“{safe(comment.quote)}” {source_links([source_id], report)}]"
    )


def strategy(report: FinalReport) -> None:
    analysis = report.strategy
    if analysis is None:
        st.info("No strategy analysis is available for this research.")
        return
    st.info(AI_NOTE, icon=":material/smart_toy:")
    st.subheader("Recommendations")
    for item in _by_priority(report):
        with st.container(border=True):
            st.markdown(f":blue-badge[{item.priority.capitalize()} priority] "
                        f"**{safe(item.statement)}**")  # fmt: skip
            st.markdown(safe(item.rationale))
            _review_note(item.review_note)
            _based_on(item, report)

    st.subheader(f"SWOT analysis for {safe(report.request.company)}")
    quadrants = {
        "Strengths": analysis.swot.strengths,
        "Weaknesses": analysis.swot.weaknesses,
        "Opportunities": analysis.swot.opportunities,
        "Threats": analysis.swot.threats,
    }
    with st.grid(columns=2, min_column_width=320):
        for title, items in quadrants.items():
            with st.container(border=True, height="stretch"):
                st.markdown(f"#### {title}")
                _insights(items, report)

    st.subheader("Analysis")
    st.markdown(f"**Pricing:** {safe(analysis.pricing_analysis)}")
    _review_note(analysis.text_notes.get("pricing_analysis"))
    st.markdown(f"**Positioning:** {safe(analysis.positioning_analysis)}")
    _review_note(analysis.text_notes.get("positioning_analysis"))
    for title, items in {
        "Competitive advantages": analysis.competitive_advantages,
        "Innovation opportunities": analysis.innovation_opportunities,
        "Competitive threats": analysis.competitive_threats,
    }.items():
        with st.expander(f"{title} ({len(items)})"):
            _insights(items, report)
    if analysis.rejected:
        with st.expander(f"Removed by the strategy review ({len(analysis.rejected)})"):
            st.caption("The collected pages contradict these points, so they were taken out.")
            for r in analysis.rejected:
                st.markdown(
                    f"**{r.section}:** {safe(r.statement)}  \n**Why removed:** {safe(r.reason)}"
                )
                st.caption(f"Evidence: {source_links(r.source_ids, report)}")


def _review_note(note: str | None) -> None:
    if note:
        st.markdown(f":orange-badge[Reviewer's note] {safe(note)}")


def _by_priority(report: FinalReport) -> list:
    rank = {"high": 0, "medium": 1, "low": 2}
    items = report.strategy.recommendations if report.strategy else []
    return sorted(items, key=lambda r: rank[r.priority])


def _insights(items: list[Insight], report: FinalReport) -> None:
    if not items:
        st.markdown("None identified")
    for item in items:
        st.markdown(f"**{safe(item.statement)}**  \n{safe(item.rationale)}")
        _review_note(item.review_note)
        _based_on(item, report)


def _based_on(item: Insight, report: FinalReport) -> None:
    if sources := source_links(item.source_ids, report):
        st.caption(f"Based on: {sources}")


def activity(report: FinalReport) -> None:
    if not report.events:
        st.info("This report was saved before activity was recorded.")
    else:
        with st.grid(min_column_width=170):
            st.metric("Search calls", sum(e.search_calls for e in report.events), border=True)
            st.metric("Extra research rounds", report.retry_rounds, border=True)
            st.metric("Errors", len(report.errors), border=True)
        st.dataframe(
            data.event_table(report),
            hide_index=True,
            placeholder="–",
            column_config={"What happened": st.column_config.TextColumn(width="large")},
            alt="Each agent step, in order, with its status and searches",
        )
    if report.errors:
        st.subheader("Errors")
        for e in report.errors:
            brand = f" ({safe(e.brand)})" if e.brand else ""
            st.error(f"**{safe(e.agent)}{brand}:** {safe(e.message)}")


def quality(report: FinalReport) -> None:
    st.caption(
        "Calculated by code from this report, not judged by AI. 80 or more is good, 50 to 79 "
        "fair, and below 50 poor."
    )
    marks = {"Good": "✓ Good", "Fair": "! Fair", "Poor": "✗ Poor"}
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Measure": m.name,
                    "Score": m.score,
                    "Rating": marks.get(m.rating, m.rating),
                    "Result": m.detail,
                    "What it asks": m.meaning,
                }
                for m in score_report(report)
            ]
        ),
        hide_index=True,
        height="content",
        placeholder="–",
        column_config={
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Result": st.column_config.TextColumn(width="large"),
            "What it asks": st.column_config.TextColumn(width="large"),
        },
        alt="Quality scores of this report",
    )
    st.subheader("Time and cost")
    with st.grid(min_column_width=170):
        for name, value in usage_summary(report).items():
            st.metric(name, value, border=True)
    st.caption("Search providers bill separately. Their cost is not included.")


def history(report: FinalReport) -> None:
    if report.mode == "demo":
        st.info("The demo has no history. Choose a live report to compare runs.")
        return
    folder = report_service.REPORTS_DIR
    try:
        unreadable = history_service.sync(folder)
        runs = history_service.past_runs(folder, report.request)
        changes = history_service.price_changes(folder, report.request)
    except sqlite3.Error as error:
        st.error(f"The history could not be opened: {safe(error)}")
        return
    if unreadable:
        st.warning(f"Skipped files that cannot be read: {safe(', '.join(unreadable))}")

    st.caption("Runs for the same company, product category and market.")
    st.subheader("Runs")
    st.dataframe(
        runs.drop(columns="file"),
        hide_index=True,
        placeholder="–",
        column_config={
            "generated_at": st.column_config.DatetimeColumn(
                "Date (UTC)", format="YYYY-MM-DD HH:mm", pinned=True
            ),
            "competitors": "Competitors",
            "products": "Products",
            "sources": "Sources",
            "searches": "Searches",
            "cost_usd": st.column_config.NumberColumn("AI cost", format="$%.3f"),
        },
        alt="Past runs with their size, cost and quality scores",
    )

    st.subheader("Price changes")
    st.caption(
        "The two most recent runs that found a price for the same product, seller and price "
        "type. Trust a change only if both runs read the same page. Different pages can show "
        "different prices without any change, for example an old announcement."
    )
    if changes.empty:
        st.info("No product has been priced at the same seller in two runs yet.")
        return
    moved = changes[changes["Change"].abs() >= 0.01]
    same_page = int(moved["Same page"].sum())
    st.markdown(
        f"{len(moved)} of {len(changes)} repeated prices are different. "
        f"Of those, {same_page} came from the same page in both runs."
    )
    if moved.empty:
        return
    date = st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")
    st.dataframe(
        moved.assign(
            **{
                "Type": moved["Type"].map({k.value: v for k, v in data.PRICE_LABELS.items()}),
                "Same page": moved["Same page"].map({True: "✓ Yes", False: "✗ No"}),
            }
        ),
        hide_index=True,
        column_config={
            "Before": st.column_config.NumberColumn(format="%.2f"),
            "Now": st.column_config.NumberColumn(format="%.2f"),
            "Change": st.column_config.NumberColumn(format="%+.2f"),
            "Change %": st.column_config.NumberColumn(format="%+.0f%%"),
            "Before date": date,
            "Now date": date,
            "Before page": st.column_config.LinkColumn(display_text="Open page"),
            "Now page": st.column_config.LinkColumn(display_text="Open page"),
        },
        alt="Prices that differ between the two most recent runs that found them",
    )


def evidence(report: FinalReport) -> None:
    st.subheader("Findings")
    st.markdown(" ".join(CONFIDENCE_BADGES.values()))
    st.caption(
        "High: supported by the manufacturer or two independent sites. Medium: one other site, "
        "or a concern such as conflicting prices. Low: partly supported or not checked."
    )
    chosen = st.pills(
        "Confidence",
        list(Confidence),
        selection_mode="multi",
        default=list(Confidence),
        format_func=lambda level: level.value.capitalize(),
        key=f"c{report.research_id}",
    )
    table = data.finding_table(report, chosen)
    if table.empty:
        st.info("No findings at the selected confidence levels.")
    else:
        st.dataframe(
            table,
            hide_index=True,
            placeholder="–",
            column_config={
                "Fact": st.column_config.TextColumn(width="large"),
                "Main source": st.column_config.LinkColumn(display_text="Open page"),
            },
            alt="Checked facts with confidence, concerns and main source",
        )

    st.subheader("Sources")
    sources = data.source_table(report)
    if sources.empty:
        st.info("No sources were collected.")
    else:
        st.dataframe(
            sources,
            hide_index=True,
            placeholder="–",
            column_config={
                "Title": st.column_config.TextColumn(width="medium"),
                "Link": st.column_config.LinkColumn(display_text="Open page"),
            },
            alt="Collected web pages and how many facts each one supports",
        )

    if report.rejected:
        with st.expander(f"Rejected claims ({len(report.rejected)})"):
            st.caption("Removed from the report because the cited pages did not support them.")
            for r in report.rejected:
                st.markdown(f"- **{safe(r.claim)}** {safe(r.reason)}")
    if report.unresolved_gaps:
        with st.expander(f"Still missing ({len(report.unresolved_gaps)})"):
            for gap in report.unresolved_gaps:
                st.markdown(f"- **{safe(gap.brand)}:** {safe(gap.missing)}")
