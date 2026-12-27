from datetime import timedelta

from agents.evidence_validator import (
    build_claims,
    build_findings,
    check_claims,
    confidence,
    merge_duplicate_news,
    price_issues,
    select_gaps,
)
from agents.strategy_analyst import build_strategy
from models.drafts import ValidationDraft, VerdictDraft
from models.schemas import (
    ClaimCheck,
    Confidence,
    Development,
    Finding,
    PricePoint,
    Product,
    ResearchRequest,
    SourceType,
    utc_now,
)
from tests.fakes import FakeLLM, gap_draft, insight, page, strategy_drafts, verdicts
from workflows.state import merge_facts, merge_id_lists, merge_sources


def price(amount, kind="retail", retailer="Shop") -> PricePoint:
    return PricePoint(amount=amount, price_type=kind, retailer=retailer, source_ids=["S1"])


def product(*prices, **extra) -> Product:
    values = {"brand": "Bolt", "name": "Unit", "model_number": "X-100", "source_ids": ["S1"]}
    return Product(**(values | extra), prices=list(prices))


def news(headline, source="S1", kind="product_launch") -> Development:
    return Development(
        brand="Bolt", kind=kind, headline=headline, summary="s", source_ids=[source]
    )


# --- Prices ---


def test_two_sale_prices_at_one_shop_conflict():
    """The first live run showed $300 on one Pioneer page and $380 on another."""
    issues = price_issues(product(price(300, "sale"), price(380, "sale"), price(430, "msrp")))
    assert len(issues) == 2
    assert all("Conflicts" in text for text in issues.values())


def test_different_shops_may_have_different_prices():
    assert price_issues(product(price(300), price(320, retailer="Other"))) == {}


def test_two_msrps_conflict_whoever_reports_them():
    assert len(price_issues(product(price(400, "msrp"), price(450, "msrp", "Other")))) == 2


def test_own_shop_conflicts_are_found_however_it_is_spelled():
    """The Phase 3 live run missed $900 against $1,000 because of the names."""
    own = [
        price(900, "sale", "Bolt (bolt.com)"),
        price(1000, "sale", "Bolt USA (usa.bolt)"),
        price(700, "sale", "Bolt (refurbished)"),
    ]
    issues = price_issues(product(*own))
    assert len(issues) == 2 and not any("700" in field for field in issues)


def test_unusually_low_price_is_flagged():
    """The first live run found a $69.99 price beside a $319.99 comparison."""
    [(field, text)] = price_issues(product(price(69.99, "sale"), price(319.99, "reference"))).items()
    assert "69.99" in field and "Unusually low" in text


# --- Claims and confidence ---


def test_each_confidence_level():
    supported = ClaimCheck(verdict="supported", source_ids=["S1"])
    shop, other = page("https://shop.example/1"), page("https://other.example/1")
    official = page("https://bolt.example", source_type=SourceType.MANUFACTURER)
    assert confidence(supported, [], [official]) is Confidence.HIGH
    assert confidence(supported, [], [shop, other]) is Confidence.HIGH
    assert confidence(supported, [], [shop, page("https://shop.example/2")]) is Confidence.MEDIUM
    assert confidence(supported, ["conflict"], [official]) is Confidence.MEDIUM
    assert confidence(ClaimCheck(verdict="partial"), [], [official]) is Confidence.LOW
    assert confidence(None, [], [official]) is Confidence.LOW


def test_verdict_only_counts_sources_the_claim_cited():
    a, b = page("https://a.example"), page("https://b.example")
    products = [
        product(source_ids=[a.source_id], bluetooth="yes"),
        product(model_number="Y-2", source_ids=[b.source_id]),
    ]
    claims = build_claims([], products, [], "US")

    def answer(prompt):
        # Claims a different product's page as evidence, and an invalid claim number
        return ValidationDraft(
            verdicts=[
                VerdictDraft(claim_number=2, verdict="supported", source_numbers=[2], reason=""),
                VerdictDraft(claim_number=99, verdict="supported", source_numbers=[1], reason=""),
            ]
        )

    checks, errors = check_claims(
        claims,
        {s.source_id: s for s in (a, b)},
        ResearchRequest(),
        FakeLLM({ValidationDraft: answer}),
    )
    [check] = checks.values()
    assert (check.verdict, check.source_ids, errors) == ("partial", [], [])


def test_checker_failure_keeps_facts_with_low_confidence():
    a = page("https://a.example")
    item = product(source_ids=[a.source_id], bluetooth="yes")
    claims = build_claims([], [item], [], "US")
    sources = {a.source_id: a}
    llm = FakeLLM({ValidationDraft: RuntimeError("down")})
    checks, errors = check_claims(claims, sources, ResearchRequest(), llm)
    findings, rejected = build_findings(claims, checks, [item], sources)
    assert len(errors) == 1 and rejected == []
    assert [(f.confidence, f.issues) for f in findings] == [("low", ["Not checked"])]


def test_old_sources_are_flagged():
    old = page("https://a.example", published_date=utc_now().date() - timedelta(days=900))
    item = product(source_ids=[old.source_id], bluetooth="yes")
    claims, sources = build_claims([], [item], [], "US"), {old.source_id: old}
    checks, _ = check_claims(
        claims, sources, ResearchRequest(), FakeLLM({ValidationDraft: verdicts()})
    )
    [finding], _ = build_findings(claims, checks, [item], sources)
    assert "18 months" in finding.issues[0]


# --- Duplicates and merging ---


def test_reports_of_the_same_launch_are_combined():
    merged = merge_duplicate_news(
        [
            news("Bolt announces DMX6526S display audio", "S1"),
            news("Bolt Australia announces DMX6526S and DMX6526DABS receivers", "S2"),
            news("Bolt announces DMX9999S display audio", "S3"),
        ]
    )
    assert [d.source_ids for d in merged] == [["S1", "S2"], ["S3"]]


def test_extra_research_fills_gaps_and_records_conflicts():
    old = product(apple_carplay="yes", bluetooth="no", screen_size_inches=6.8)
    new = product(
        price(400),
        apple_carplay="wireless",
        bluetooth="yes",
        screen_size_inches=7,
        warranty="1 year",
        source_ids=["S2"],
    )
    [merged] = merge_facts({"k": old}, {"k": new}).values()
    assert merged.apple_carplay == "wireless"  # more precise, not a conflict
    assert (merged.warranty, len(merged.prices)) == ("1 year", 1)
    assert merged.source_ids == ["S1", "S2"]
    assert merged.screen_size_inches == 6.8
    assert set(merged.conflicts) == {"bluetooth", "screen_size_inches"}
    assert merge_id_lists({"a": ["1"]}, {"a": ["1", "2"]}) == {"a": ["1", "2"]}


def test_wired_and_wireless_is_the_most_precise_answer():
    def merged(before, after):
        facts = merge_facts(
            {"k": product(apple_carplay=before)}, {"k": product(apple_carplay=after)}
        )
        return facts["k"].apple_carplay, bool(facts["k"].conflicts)

    both = "wired and wireless"
    assert merged("wireless", both) == merged(both, "wired") == merged("yes", both) == (both, False)
    assert merged("wired", "wireless") == ("wired", True)
    assert merged("no", "yes") == ("no", True)


def test_page_keeps_its_official_label():
    seen_first = page("https://bolt.com", "a long excerpt")
    labelled = page("https://bolt.com", "short", source_type=SourceType.MANUFACTURER)
    key = seen_first.source_id
    for first, second in ((seen_first, labelled), (labelled, seen_first)):
        result = merge_sources({key: first}, {key: second})[key]
        assert result.source_type == "manufacturer"
        assert "a long excerpt" in result.excerpt and "short" in result.excerpt


def test_same_text_is_not_stored_twice():
    part, whole = page(excerpt="costs $340"), page(excerpt="It costs $340 today")
    key = part.source_id
    for first, second in ((part, whole), (whole, part), (whole, whole)):
        assert merge_sources({key: first}, {key: second})[key].excerpt == whole.excerpt


# --- Gaps ---


def test_gaps_are_limited_and_never_repeat_a_search():
    draft = gap_draft(
        ("bolt", "Bolt old search"), ("Bolt", "q1"), ("Bolt", "q2"), ("Bolt", "q3"), ("Ghost", "q")
    )
    gaps = select_gaps(draft, ["Bolt"], ["bolt OLD search"])
    assert [(g.brand, g.suggested_query) for g in gaps] == [("Bolt", "q1"), ("Bolt", "q2")]


# --- Strategy ---


def test_finding_numbers_are_removed_from_the_text():
    findings = [Finding(claim="c", confidence="high", source_ids=["S1"])]
    drafts = strategy_drafts(brand_comparison="Both have it (1, 12 and 3). Sold since (2023).")
    text = build_strategy(*drafts.values(), findings).brand_comparison
    assert text == "Both have it. Sold since (2023)."


def test_strategy_points_without_evidence_are_dropped():
    findings = [Finding(claim="c", confidence="high", source_ids=["S1"])]
    drafts = strategy_drafts(
        feature_gaps=[insight("Good", [1]), insight("Invented", []), insight("Bad number", [9])]
    )
    strategy = build_strategy(*drafts.values(), findings)
    assert [(i.statement, i.source_ids) for i in strategy.feature_gaps] == [("Good", ["S1"])]
