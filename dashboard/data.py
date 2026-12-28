"""Turns a FinalReport into tables for the dashboard. No Streamlit code here,
so every calculation can be tested on its own."""

import re
from collections import Counter
from pathlib import Path
from statistics import median

import pandas as pd
from pydantic import ValidationError

from models.schemas import (
    BrandSentiment,
    CommentKind,
    Confidence,
    FeatureSupport,
    FinalReport,
    PriceType,
    Product,
    Source,
)
from services.product_specs import (
    HIGH_POWER_WATTS,
    built_in_amplifier,
    dual_voice_coils,
    has_screens,
    high_power,
    impedance,
    includes_enclosure,
    rms_watts,
    shallow_mount,
    size_inches,
    spec_conflicts,
)
from services.sentiment_service import sample_note, top_themes, websites

DEMO_FILE = Path(__file__).resolve().parent.parent / "data" / "sample_research.json"

PRICE_LABELS = {
    PriceType.MSRP: "List price (MSRP)",
    PriceType.SALE: "Sale price",
    PriceType.RETAIL: "Retail price",
    PriceType.REFERENCE: "Crossed-out price",
}
SEGMENTS = ("Entry-level", "Mid-range", "Premium")


# --- Loading -----------------------------------------------------------------


def load_report(path: Path) -> FinalReport | None:
    """Read a saved report. Returns None if the file is missing or damaged."""
    try:
        return FinalReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, UnicodeDecodeError):
        return None


def saved_reports(folder: Path) -> list[Path]:
    """Newest first. File names start with the date and time."""
    return sorted(folder.glob("*.json"), key=lambda p: p.name, reverse=True)


# --- Safe text ---------------------------------------------------------------


def safe(text: object) -> str:
    """Show web text as plain text: no hidden images, links or formatting."""
    one_line = " ".join(str(text).split())
    return re.sub(r"([\\`*_{}\[\]()#+!|$<>~:])", r"\\\1", one_line)


def link(source: Source, text: str | None = None) -> str:
    url = re.sub(r"[()<>\s]", lambda m: f"%{ord(m[0]):02X}", source.url)
    return f"[{safe(text or source.title or site(source))}]({url})"


def site(source: Source) -> str:
    return source.url.split("/")[2].lower().removeprefix("www.")


def source_links(source_ids: list[str], report: FinalReport) -> str:
    """Markdown links named after each website, without repeating a page.

    A second page from the same site is named "site.com (2)".
    """
    found = [report.sources[i] for i in dict.fromkeys(source_ids) if i in report.sources]
    seen: Counter = Counter()
    links = []
    for source in found:
        name = site(source)
        seen[name] += 1
        links.append(link(source, name if seen[name] == 1 else f"{name} ({seen[name]})"))
    return ", ".join(links)


def first_url(source_ids: list[str], report: FinalReport) -> str | None:
    return next((report.sources[i].url for i in source_ids if i in report.sources), None)


# --- Summary -----------------------------------------------------------------


def verified_count(report: FinalReport) -> int:
    """High and medium confidence only. Low means weak or unchecked evidence."""
    return sum(f.confidence != Confidence.LOW for f in report.findings)


def confidence_text(counts: Counter) -> str:
    parts = [f"{counts[level]} {level.value}" for level in Confidence if counts[level]]
    return ", ".join(parts) or "Not checked"


def brand_confidence(brand: str, report: FinalReport) -> str:
    return confidence_text(Counter(f.confidence for f in report.findings if f.brand == brand))


def brands(report: FinalReport) -> list[str]:
    """The researched company first, then competitors in order of relevance."""
    order = [report.request.company, *(c.name for c in report.competitors)]
    return list(dict.fromkeys([*order, *(p.brand for p in report.products)]))


# --- Products and prices -----------------------------------------------------


def main_currency(report: FinalReport) -> str:
    """Prices in different currencies must not be compared, so we pick one."""
    counts = Counter(price.currency for p in report.products for price in p.prices)
    return counts.most_common(1)[0][0] if counts else "USD"


def money(amount: float, currency: str) -> str:
    return f"${amount:,.2f}" if currency == "USD" else f"{currency} {amount:,.2f}"


def _lowest(product: Product, currency: str, *kinds: PriceType) -> float | None:
    return min(
        (p.amount for p in product.prices if p.currency == currency and p.price_type in kinds),
        default=None,
    )


def list_price(product: Product, currency: str) -> float | None:
    return _lowest(product, currency, PriceType.MSRP)


def store_price(product: Product, currency: str) -> float | None:
    return _lowest(product, currency, PriceType.RETAIL, PriceType.SALE)


def tier_price(product: Product, currency: str) -> float | None:
    """The list price sets the tier, so a temporary sale does not change it."""
    return list_price(product, currency) or store_price(product, currency)


def segments(report: FinalReport) -> tuple[dict[str, str], tuple[float, float] | None]:
    """Split priced products into three groups of about the same size.

    Returns {product key: segment} and the two price limits. The limits come from
    the products found, because fixed limits would not suit other categories.
    """
    currency = main_currency(report)
    prices = {p.key: tier_price(p, currency) for p in report.products}
    known = {key: price for key, price in prices.items() if price is not None}
    if len(set(known.values())) < 3:
        return {}, None
    low, high = pd.Series(known).quantile([1 / 3, 2 / 3])
    names = {
        key: SEGMENTS[0] if price <= low else SEGMENTS[1] if price <= high else SEGMENTS[2]
        for key, price in known.items()
    }
    return names, (float(low), float(high))


def product_table(report: FinalReport) -> pd.DataFrame:
    currency = main_currency(report)
    segment, _ = segments(report)
    screens = has_screens(report.products)
    rows = []
    for p in report.products:
        checks = Counter(f.confidence for f in report.findings if f.subject == p.key)
        conflicts = p.conflicts | ({} if screens else spec_conflicts(p, report.sources))
        rows.append(
            {
                "Brand": p.brand,
                "Model": p.model_number or p.name,
                "Name": p.name,
                "Lowest store price": store_price(p, currency),
                "List price": list_price(p, currency),
                "Segment": segment.get(p.key),
                "Screen" if screens else "Size": size_inches(p, screens),
                # Receivers list watts per channel, which stay in the Audio column.
                "Power": None if screens else rms_watts(p),
                "Impedance": None if screens else impedance(p),
                "CarPlay": _support(p.apple_carplay),
                "Android Auto": _support(p.android_auto),
                "Bluetooth": _support(p.bluetooth),
                "GPS": _support(p.gps_navigation),
                "Wireless": p.wireless_connectivity,
                "Display": p.display_type,
                "Audio": p.audio_specifications,
                "Camera": p.camera_support,
                "Warranty": p.warranty,
                "Released": p.release_date,
                "Evidence": confidence_text(checks),
                "Conflicts": "; ".join(
                    f"{k.replace('_', ' ').capitalize()}: {v}" for k, v in conflicts.items()
                )
                or None,
                "Source": first_url(p.source_ids, report),
            }
        )
    return pd.DataFrame(rows)


def default_comparison(report: FinalReport) -> list[str]:
    """One product per brand: the main brand's best documented one, and the rivals'
    products closest to it in price."""
    currency = main_currency(report)

    def known_facts(p: Product) -> int:
        texts = (p.screen_size_inches, p.wireless_connectivity, p.display_type, p.camera_support)
        supports = (p.apple_carplay, p.android_auto, p.bluetooth, p.gps_navigation)
        return sum(t is not None for t in texts) + sum(
            s != FeatureSupport.UNKNOWN for s in supports
        )

    chosen: list[str] = []
    target = None
    for brand in brands(report):
        items = [p for p in report.products if p.brand == brand]
        if not items:
            continue

        def rank(p: Product) -> tuple:
            price = tier_price(p, currency)
            distance = abs(price - target) if price is not None and target is not None else 0
            return (price is None, distance, -known_facts(p))

        best = min(items, key=rank)
        chosen.append(best.key)
        if target is None:
            target = tier_price(best, currency)
    return chosen


def comparison_grid(report: FinalReport, keys: list[str]) -> pd.DataFrame:
    """Features down the side, one column per product. Cells are safe Markdown."""
    currency = main_currency(report)
    table = product_table(report)
    rows = {p.key: row for p, row in zip(report.products, table.to_dict("records"), strict=True)}
    products = {p.key: p for p in report.products}
    grid = []
    for name in table.columns:
        if name in ("Brand", "Model", "Source"):
            continue
        values = [rows[key][name] for key in keys]
        if all(pd.isna(v) for v in values):
            continue
        line = {"Feature": name}
        for key, value in zip(keys, values, strict=True):
            if pd.isna(value):
                text = "Not available"
            elif name in ("List price", "Lowest store price"):
                text = money(value, currency)
            elif name in ("Screen", "Size"):
                text = f"{value:g} inches"
            elif name == "Power":
                text = f"{value:,.0f} W RMS"
            else:
                text = str(value)
            line[products[key].label] = safe(text)
        grid.append(line)
    grid.append(
        {"Feature": "Sources"}
        | {products[k].label: source_links(products[k].source_ids, report) for k in keys}
    )
    return pd.DataFrame(grid)


def _support(value: FeatureSupport) -> str | None:
    return None if value == FeatureSupport.UNKNOWN else value.value.capitalize()


def price_table(report: FinalReport) -> pd.DataFrame:
    """Every price found in the main currency, one row each."""
    currency = main_currency(report)
    rows = [
        {
            "Brand": p.brand,
            "Product": p.label,
            "Price": price.amount,
            "Type": PRICE_LABELS[price.price_type],
            "Seller": price.retailer,
            "Availability": price.availability,
            "Source": first_url(price.source_ids, report),
        }
        for p in report.products
        for price in p.prices
        if price.currency == currency
    ]
    return pd.DataFrame(rows)


def other_currency_count(report: FinalReport) -> int:
    currency = main_currency(report)
    return sum(price.currency != currency for p in report.products for price in p.prices)


def list_versus_store(report: FinalReport) -> pd.DataFrame:
    """Products that have both a manufacturer's list price and a store price."""
    currency = main_currency(report)
    rows = []
    for p in report.products:
        listed, store = list_price(p, currency), store_price(p, currency)
        if listed and store:
            rows.append(
                {
                    "Product": p.label,
                    "List price": listed,
                    "Lowest store price": store,
                    "Difference": store - listed,
                    "Difference %": (store - listed) / listed * 100,
                }
            )
    return pd.DataFrame(rows)


def segment_table(report: FinalReport) -> pd.DataFrame:
    """The middle price of each brand in each segment, compared with the main brand."""
    currency = main_currency(report)
    names, _ = segments(report)
    company = report.request.company
    rows = []
    for segment in SEGMENTS:
        by_brand: dict[str, list[float]] = {}
        for p in report.products:
            if names.get(p.key) == segment:
                by_brand.setdefault(p.brand, []).append(tier_price(p, currency))
        base = median(by_brand[company]) if company in by_brand else None
        for brand in brands(report):
            if brand in by_brand:
                middle = median(by_brand[brand])
                rows.append(
                    {
                        "Segment": segment,
                        "Brand": brand,
                        "Products": len(by_brand[brand]),
                        "Median price": middle,
                        "Versus main brand": None
                        if base is None or brand == company
                        else middle - base,
                    }
                )
    return pd.DataFrame(rows)


# --- Feature matrix ----------------------------------------------------------

BOTH = FeatureSupport.WIRED_AND_WIRELESS


def _any_support(value: FeatureSupport) -> bool | None:
    if value == FeatureSupport.UNKNOWN:
        return None
    return value != FeatureSupport.NO


def _wireless(value: FeatureSupport) -> bool | None:
    # A plain "yes" does not say whether it is wireless, so it stays unknown.
    if value in (FeatureSupport.UNKNOWN, FeatureSupport.YES):
        return None
    return value in (FeatureSupport.WIRELESS, BOTH)


def _text_support(value: str | None) -> bool | None:
    if not value:
        return None
    return not re.match(r"(no|none|not)\b", value.strip(), re.IGNORECASE)


FEATURES = {
    "Apple CarPlay": lambda p: _any_support(p.apple_carplay),
    "Wireless Apple CarPlay": lambda p: _wireless(p.apple_carplay),
    "Android Auto": lambda p: _any_support(p.android_auto),
    "Wireless Android Auto": lambda p: _wireless(p.android_auto),
    "Bluetooth": lambda p: _any_support(p.bluetooth),
    "GPS navigation": lambda p: _any_support(p.gps_navigation),
    "Camera support": lambda p: _text_support(p.camera_support),
    "Screen of 9 inches or more": lambda p: None
    if p.screen_size_inches is None
    else p.screen_size_inches >= 9,
}


# For products without a screen, such as subwoofers and speakers
SPEAKER_FEATURES = {
    "Built-in amplifier": built_in_amplifier,
    "Enclosure included": includes_enclosure,
    "Shallow mount": shallow_mount,
    "Dual voice coils": dual_voice_coils,
    f"{HIGH_POWER_WATTS} W RMS or more": high_power,
}


def _features(report: FinalReport) -> dict:
    if has_screens(report.products):
        return FEATURES
    # Bluetooth can apply to a speaker too, but a screen size cannot.
    general = {name: check for name, check in FEATURES.items() if not name.startswith("Screen")}
    return general | SPEAKER_FEATURES


def feature_matrix(report: FinalReport) -> pd.DataFrame:
    """One row per feature, one column per brand. Unknown is never shown as "no".

    Features that are unknown for every product are left out: for subwoofers, a row
    about CarPlay says nothing.
    """
    rows = []
    features = _features(report)
    for feature, check in features.items():
        if all(check(p) is None for p in report.products):
            continue
        row = {"Feature": feature}
        for brand in brands(report):
            answers = [check(p) for p in report.products if p.brand == brand]
            row[brand] = _cell(answers)
        rows.append(row)
    return pd.DataFrame(rows)


def _cell(answers: list[bool | None]) -> str:
    total, yes, unknown = len(answers), answers.count(True), answers.count(None)
    if not total:
        return "No products found"
    if yes:
        return f"✓ {yes} of {total}" + (f" ({unknown} unknown)" if unknown else "")
    return f"? None confirmed ({unknown} unknown)" if unknown else f"✗ None of {total}"


# --- Customer reviews --------------------------------------------------------


def sentiment_table(report: FinalReport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Brand": item.brand,
                "Reviews": len(item.reviews),
                "Websites": len(websites(item, report)),
                "Sample": sample_note(item),
                "Praised": top_themes(item, CommentKind.PRAISE) or None,
                "Complaints": top_themes(item, CommentKind.COMPLAINT) or None,
                "Requests": top_themes(item, CommentKind.REQUEST) or None,
            }
            for item in report.sentiment or []
        ]
    )


def comment_table(item: BrandSentiment, report: FinalReport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Kind": c.kind.value.capitalize(),
                "Theme": c.theme.value.capitalize(),
                "Product": review.product,
                "Point": c.summary,
                "Customer's words": c.quote,
                "Source": first_url([review.source_id], report),
            }
            for review in item.reviews
            for c in review.comments
        ]
    )


# --- Evidence and activity ---------------------------------------------------


def source_table(report: FinalReport) -> pd.DataFrame:
    backed: dict[str, Counter] = {}
    for finding in report.findings:
        for source_id in finding.source_ids:
            backed.setdefault(source_id, Counter())[finding.confidence] += 1
    rows = [
        {
            "Title": s.title,
            "Site": site(s),
            "Type": s.source_type.value.replace("_", " ").capitalize(),
            "Published": s.published_date,
            "Retrieved": s.retrieved_at.date(),
            "Facts supported": sum(backed.get(source_id, Counter()).values()),
            "Confidence of those facts": confidence_text(backed[source_id])
            if source_id in backed
            else None,
            "Found with": s.provider.value.replace("_", ".").capitalize(),
            "Link": s.url,
        }
        for source_id, s in report.sources.items()
    ]
    table = pd.DataFrame(rows)
    return table.sort_values("Facts supported", ascending=False) if rows else table


def finding_table(report: FinalReport, levels: list[Confidence]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Fact": f.claim,
                "Brand": f.brand,
                "Confidence": f.confidence.value.capitalize(),
                "Concerns": "; ".join(f.issues) or None,
                "Sources": len(f.source_ids),
                "Main source": first_url(f.source_ids, report),
            }
            for f in report.findings
            if f.confidence in levels
        ]
    )


def event_table(report: FinalReport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Time (UTC)": e.at.strftime("%H:%M:%S"),
                "Agent": e.agent,
                "Brand": e.brand,
                "Status": e.status.value.capitalize(),
                "What happened": e.message,
                "Searches": e.search_calls,
            }
            for e in report.events
        ]
    )
