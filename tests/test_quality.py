"""Quality scoring: every number here can be checked by hand."""

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from models.schemas import AgentEvent, Development, Finding, Insight, StrategyAnalysis, SwotAnalysis
from services.llm_service import UsageCounter
from services.quality_service import score_report, usage_summary
from services.report_service import to_markdown
from tests.fakes import page
from tests.test_dashboard import DEMO, price, product, report_of

SHOP = page("https://shop.example/a", "Acme X-100 costs $399.99")


def scores(report, **changes):
    return {m.name: m for m in score_report(report.model_copy(update=changes))}


def cite(item):
    return item.model_copy(update={"source_ids": [SHOP.source_id]})


def test_invented_price_lowers_accuracy():
    item = cite(product("X-100", prices=[cite(price(399.99)), cite(price(123))]))
    metric = scores(report_of(item), sources={SHOP.source_id: SHOP})["Evidence accuracy"]
    assert metric.score == 66 and metric.rating == "Fair"  # model and one price of three


def test_missing_page_lowers_citation_coverage():
    items = report_of(cite(product("A")), product("B"))
    assert scores(items, sources={SHOP.source_id: SHOP})["Citation coverage"].score == 50


def test_undated_and_old_news_is_not_fresh():
    report = report_of()
    today = report.generated_at.date()
    news = [
        Development(brand="Acme", kind="business", headline="h", summary="s", event_date=when,
                    source_ids=["S1"])
        for when in (today, today.replace(year=today.year - 1), None)
    ]  # fmt: skip
    assert scores(report, developments=news)["News freshness"].score == 33


def test_low_confidence_lowers_evidence_strength():
    findings = [
        Finding(claim="c", confidence=level, source_ids=["S1"]) for level in ("high", "low")
    ]
    assert scores(report_of(), findings=findings)["Evidence strength"].score == 50


def test_strategy_is_scored_only_when_it_was_reviewed():
    points = [
        Insight(statement="a", rationale="r"),
        Insight(statement="b", rationale="r", review_note="Doubtful"),
    ]
    strategy = StrategyAnalysis(
        brand_comparison="", pricing_analysis="", positioning_analysis="",
        swot=SwotAnalysis(strengths=points),
    )  # fmt: skip
    report = report_of().model_copy(update={"strategy": strategy})
    assert scores(report)["Strategy reliability"].score is None
    events = [AgentEvent(agent="Strategy Review", status="completed")]
    assert scores(report, events=events)["Strategy reliability"].score == 50


def test_empty_report_is_not_measured_instead_of_perfect():
    result = scores(report_of())
    assert result["Competitor relevance"].score == 0
    assert result["Evidence accuracy"].rating == "Not measured"
    assert usage_summary(report_of())["AI cost"] == "Not recorded"


def test_usage_adds_up_real_costs():
    counter = UsageCounter()
    for _ in range(2):
        message = AIMessage(
            "x",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            response_metadata={"cost": 0.01},
        )
        counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
    used = counter.summary("m")
    assert (used.llm_calls, used.input_tokens, used.output_tokens) == (2, 20, 10)
    assert round(used.cost_usd, 4) == 0.02


def test_quality_is_in_the_download():
    assert "## Report quality" in to_markdown(DEMO)
