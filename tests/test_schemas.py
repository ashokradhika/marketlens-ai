import pytest
from pydantic import ValidationError

from models.schemas import (
    Competitor,
    FeatureSupport,
    FinalReport,
    OverlapScores,
    PricePoint,
    Product,
    ResearchRequest,
    Source,
    display,
)


def make_competitor() -> Competitor:
    return Competitor(
        name="Example Audio",
        product_categories=["receivers"],
        overlap=OverlapScores(
            product_portfolio=100,
            target_customer=50,
            geographic_presence=100,
            pricing_segment=0,
            distribution_channel=0,
        ),
        reason="Sells similar receivers",
        source_ids=["S1"],
    )


def test_request_defaults():
    request = ResearchRequest()
    assert request.company == "Pioneer Electronics"
    assert request.geography == "United States"
    assert request.competitor_count == 3
    assert "Pioneer DJ" in request.excluded_topics


def test_request_rejects_unsupported_news_range():
    with pytest.raises(ValidationError):
        ResearchRequest(news_days=45)


def test_relevance_score_is_a_weighted_average():
    assert make_competitor().relevance_score == 60  # 35 + 10 + 15


def test_facts_need_at_least_one_source():
    with pytest.raises(ValidationError):
        Product(brand="A", name="B", source_ids=[])
    with pytest.raises(ValidationError):
        PricePoint(amount=100, price_type="msrp", source_ids=[])


def test_missing_product_details_stay_unknown():
    product = Product(brand="A", name="B", source_ids=["S1"])
    assert product.apple_carplay is FeatureSupport.UNKNOWN
    assert display(product.warranty) == "Not available"
    assert display(0) == "0"


def test_model_numbers_match_despite_formatting():
    first = Product(brand="Pioneer", name="X", model_number="DMH-W4600NEX", source_ids=["S1"])
    second = Product(brand="PIONEER", name="Y", model_number="dmh w4600nex", source_ids=["S2"])
    other = Product(brand="Pioneer", name="X", model_number="DMH-W4660NEX", source_ids=["S1"])
    assert first.key == second.key
    assert first.key != other.key


def test_same_page_gets_same_source_id():
    def source_id(url: str) -> str:
        return Source(title="t", url=url, provider="tavily", excerpt="e").source_id

    assert source_id("https://www.example.com/a/?utm_source=x") == source_id("http://example.com/a")
    assert source_id("https://example.com/a?id=1") != source_id("https://example.com/a?id=2")


def test_source_rejects_unsafe_links():
    with pytest.raises(ValidationError):
        Source(title="t", url="javascript:alert(1)", provider="exa", excerpt="e")


def test_report_can_be_saved_and_loaded():
    report = FinalReport(
        research_id="r1", mode="demo", request=ResearchRequest(), competitors=[make_competitor()]
    )
    text = report.model_dump_json()
    assert '"relevance_score":60' in text
    assert FinalReport.model_validate_json(text) == report
