"""The strategy review, including the real mistake that led to it (with fictional names)."""

import pytest

from agents.strategy_reviewer import ABSENCE, details_not_found, find_passages, review_strategy
from models.drafts import ReviewDraft
from models.schemas import (
    Finding,
    Insight,
    Recommendation,
    ResearchRequest,
    StrategyAnalysis,
    SwotAnalysis,
)
from recheck_strategy import recheck
from services.report_service import to_markdown
from tests.fakes import FakeLLM, page, review, strategy_drafts
from tests.test_dashboard import report_of

GUIDE = page(
    "https://guide.example/best",
    "# Best receivers\n## #1. Acme X-900\nQuick specs:\n- Outputs: 6\n"
    "- Cameras: backup-camera input plus second camera input\n"
    "## #2. Bolt B-200\n- Cameras: 2 camera inputs",
    "Buying guide",
)
SOURCES = {GUIDE.source_id: GUIDE}
FINDINGS = [
    Finding(claim="Acme X-100, camera support: one input", confidence="high", source_ids=["S1"]),
    Finding(claim="Bolt BB-200, MSRP USD 399.99", confidence="high", source_ids=["S2"]),
]
ADVICE = Recommendation(
    priority="high",
    statement="Add a second camera input",
    rationale="No Acme receiver has more than one",
    source_ids=["S1"],
    search_terms=["second camera", "camera inputs"],
)


def run_review(judge, advice=ADVICE, **changes):
    strategy = StrategyAnalysis(
        brand_comparison="Similar", pricing_analysis="Similar", positioning_analysis="Similar",
        swot=SwotAnalysis(weaknesses=[Insight(statement="One camera", rationale="Few inputs")]),
        recommendations=[advice],
    )  # fmt: skip
    llm = FakeLLM({ReviewDraft: judge if isinstance(judge, Exception) else review(judge)})
    state = {
        "strategy": strategy, "findings": FINDINGS, "sources": SOURCES,
        "request": ResearchRequest(company="Acme"),
    }  # fmt: skip
    return review_strategy(state | changes, llm), llm


def test_missed_product_is_found_in_the_page_text():
    passages = find_passages(ADVICE.search_terms, "Acme", SOURCES)
    assert "Acme X-900" in passages[0].text and "second camera input" in passages[0].text


def test_reviewer_receives_the_counter_evidence():
    _, llm = run_review(lambda point: ("holds", ""))
    assert "Acme X-900" in llm.prompts[0].split("Passages from")[1]


def test_contradicted_advice_is_removed_and_explained():
    def judge(point):
        return ("contradicted", "The X-900 has two") if "Recomm" in point else ("holds", "")

    result, _ = run_review(judge)
    strategy = result["strategy"]
    assert strategy.recommendations == [] and len(strategy.swot.weaknesses) == 1
    [removed] = strategy.rejected
    assert removed.reason == "The X-900 has two" and removed.source_ids == [GUIDE.source_id]
    report = report_of().model_copy(update={"strategy": strategy, "sources": SOURCES})
    assert "Removed by the strategy review" in to_markdown(report)


def test_removal_needs_evidence():
    result, _ = run_review(lambda point: ("contradicted", "I think so"), sources={})
    assert result["strategy"].rejected == []
    assert "I think so" in result["strategy"].recommendations[0].review_note


def test_weak_advice_cannot_be_high_priority():
    result, _ = run_review(lambda point: ("weak", "Only one page"))
    [advice] = result["strategy"].recommendations
    assert advice.priority == "medium" and "Only one page" in advice.review_note
    assert result["strategy"].text_notes["pricing_analysis"] == "Only one page"


def test_good_advice_is_unchanged():
    result, _ = run_review(lambda point: ("holds", ""))
    assert result["strategy"].recommendations == [ADVICE]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The BB-200 costs $399.99", []),
        ("The BB-200 costs about $400", []),
        ("The BB-200 costs $50 more", []),
        ("The BB-200-class receivers", []),
        ("The ZZ-900 costs USD 1,250.00.", ["ZZ-900", "$1,250.00"]),
    ],
)
def test_invented_models_and_prices_are_spotted(text, expected):
    assert details_not_found(text, FINDINGS) == expected


def test_recheck_redoes_only_the_strategy():
    llm = FakeLLM({ReviewDraft: review()} | strategy_drafts())
    before = report_of().model_copy(update={"findings": FINDINGS, "sources": SOURCES})
    after = recheck(before, llm)
    [advice] = after.strategy.recommendations
    assert advice.search_terms == ["feature", "new feature"] and before.strategy is None
    assert after.findings == before.findings and len(after.events) == 2


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("Sony lists an HDMI input, and no Pioneer finding lists one.", True),
        ("LDAC was not found in Pioneer's findings.", True),
        ("Pioneer's Bluetooth listings do not mention it.", True),
        ("Every Pioneer output found is 4V or 2V.", True),
        ("Pioneer's list price is $80 above Sony's.", False),
        ("The DMH-1800NEX supports only wired CarPlay.", False),
    ],
)
def test_claims_that_rely_on_something_not_found(text, flagged):
    assert bool(ABSENCE.search(text)) is flagged
