"""Runs the whole graph offline with fictional brands."""

import threading

from models.drafts import (
    AdviceDraft,
    DiscoveryDraft,
    ExtractionDraft,
    GapReviewDraft,
    QueryPlanDraft,
    ReviewDraft,
    SentimentDraft,
    ValidationDraft,
)
from models.schemas import FinalReport, ResearchRequest, utc_now
from services.report_service import save_report, to_markdown
from tests.fakes import (
    FakeLLM,
    FakeProvider,
    competitor_draft,
    discovery_draft,
    extraction_draft,
    gap_draft,
    page,
    plan_draft,
    price_draft,
    product_draft,
    review,
    strategy_drafts,
    verdicts,
)
from tools.search_provider import SearchError, SearchService
from workflows.research_graph import build_graph
from workflows.state import new_state

# Most tests count searches, so customer reviews have their own test.
REQUEST = ResearchRequest(company="Acme", category="receivers", customer_sentiment=False)


def respond(query):
    if query.text == "Acme rivals":
        return [page("https://guide.example/1", "Acme vs Bolt. See bolt.example", "Guide")]
    brand = query.text.split()[0]
    return [page(f"https://shop.example/{brand}", f"{brand} X-100 is $399.99", f"{brand} | [deal]")]


def fake_llm(changes: dict | None = None) -> FakeLLM:
    answers = {
        QueryPlanDraft: plan_draft(),
        DiscoveryDraft: discovery_draft(competitor_draft("Bolt", website="bolt.example")),
        ExtractionDraft: extraction_draft([product_draft(prices=[price_draft()])]),
        ValidationDraft: verdicts(),
        GapReviewDraft: gap_draft(),
        ReviewDraft: review(),
        SentimentDraft: SentimentDraft(reviews=[]),
    } | strategy_drafts()
    return FakeLLM(answers | (changes or {}))


def run(llm, provider, max_calls=50, request=REQUEST):
    graph = build_graph(llm, SearchService([provider], max_calls))
    return graph.invoke(new_state(request))


def test_full_run_produces_a_cited_report(tmp_path):
    provider = FakeProvider(respond)
    report = run(fake_llm(), provider)["report"]

    assert [c.name for c in report.competitors] == ["Bolt"]
    assert sorted(p.brand for p in report.products) == ["Acme", "Bolt"]
    assert (report.errors, report.rejected, report.retry_rounds) == ([], [], 0)
    # 1 discovery search, then the same 2 searches for each of 2 brands
    assert len(provider.queries) == 5
    assert ("bolt.example",) in [q.include_domains for q in provider.queries]

    text = to_markdown(report)
    assert "USD 399.99 (retail, Shop) [" in text
    assert "https://shop.example/Bolt" in text
    assert "Bolt \\| \\[deal\\]" in text  # web text cannot break the table
    assert "AI-generated opinion" in text and "Add a feature" in text

    markdown_path, json_path = save_report(report, tmp_path)
    assert markdown_path.read_text(encoding="utf-8") == text
    assert FinalReport.model_validate_json(json_path.read_text(encoding="utf-8")) == report


def test_planner_is_told_todays_date():
    llm = fake_llm()
    run(llm, FakeProvider(respond))
    assert llm.prompts[0].startswith(f"Today: {utc_now().date()}")


def test_workers_run_at_the_same_time():
    """Each brand waits for the other. One at a time, this would time out."""
    meeting = threading.Barrier(2, timeout=5)

    def wait_for_other(query):
        if query.text.endswith("receivers"):
            meeting.wait()
        return respond(query)

    assert run(fake_llm(), FakeProvider(wait_for_other))["errors"] == []


def test_unsupported_facts_are_removed_and_listed():
    llm = fake_llm(
        {ValidationDraft: verdicts(lambda c: "unsupported" if "price" in c else "supported")}
    )
    report = run(llm, FakeProvider(respond))["report"]
    assert all(p.prices == [] for p in report.products)
    assert len(report.rejected) == 2
    assert "Rejected: Acme X-100, retail price USD 399.99" in to_markdown(report)


def test_products_from_another_market_are_removed():
    llm = fake_llm(
        {ValidationDraft: verdicts(lambda c: "unsupported" if "Bolt X-100 is sold" in c else "supported")}
    )
    report = run(llm, FakeProvider(respond))["report"]
    assert [p.brand for p in report.products] == ["Acme"]
    assert not [f for f in report.findings if "Bolt X-100" in f.claim]


def test_retries_stop_after_two_rounds():
    counter = iter(range(100))
    provider = FakeProvider(respond)
    llm = fake_llm({GapReviewDraft: lambda prompt: gap_draft(("Bolt", f"Bolt q{next(counter)}"))})
    state = run(llm, provider)
    assert state["retry_count"] == 2
    assert [q.text for q in provider.queries[5:]] == ["Bolt q0", "Bolt q1"]
    assert state["report"].unresolved_gaps  # still reported honestly
    assert state["strategy"] is not None


def test_no_retry_when_search_limit_is_used_up():
    provider = FakeProvider(respond)
    llm = fake_llm({GapReviewDraft: gap_draft(("Bolt", "Bolt more"))})
    assert run(llm, provider, max_calls=5)["retry_count"] == 0
    assert len(provider.queries) == 5


def test_retry_only_pays_to_check_new_claims():
    llm = fake_llm({GapReviewDraft: gap_draft(("Bolt", "Bolt more"))})
    run(llm, FakeProvider(respond))
    checks = [p for p in llm.prompts if "\nClaims:\n" in p]
    assert len(checks) == 2  # one per brand; the retry found no new pages


def test_planning_failure_spends_no_searches():
    provider = FakeProvider(respond)
    report = run(fake_llm({QueryPlanDraft: RuntimeError("no credit")}), provider)["report"]
    assert provider.queries == []
    assert "no credit" in to_markdown(report)


def test_search_outage_still_gives_a_report():
    def down(query):
        raise SearchError("service down")

    report = run(fake_llm(), FakeProvider(down))["report"]
    assert report.products == []
    assert "service down" in to_markdown(report)


def test_one_brand_failing_does_not_stop_the_other():
    def extract(prompt):
        if prompt.startswith("Brand: Bolt"):
            return RuntimeError("bad answer")
        return extraction_draft([product_draft()])

    report = run(fake_llm({ExtractionDraft: extract}), FakeProvider(respond))["report"]
    assert [p.brand for p in report.products] == ["Acme"]
    assert [e.brand for e in report.errors] == ["Bolt"]


def test_a_crashing_worker_does_not_stop_the_run():
    def crash(query):
        if query.text.startswith("Bolt"):
            raise ZeroDivisionError("bug")
        return respond(query)

    report = run(fake_llm(), FakeProvider(crash))["report"]
    assert [p.brand for p in report.products] == ["Acme"]
    assert "ZeroDivisionError" in report.errors[0].message


def test_strategy_failure_still_gives_the_facts():
    report = run(fake_llm({AdviceDraft: RuntimeError("down")}), FakeProvider(respond))["report"]
    assert report.strategy is None and report.products
    assert "Not available" in to_markdown(report)


def test_review_outage_marks_the_strategy_as_not_checked():
    report = run(fake_llm({ReviewDraft: RuntimeError("down")}), FakeProvider(respond))["report"]
    [advice] = report.strategy.recommendations
    assert "Not checked" in advice.review_note and advice.priority == "medium"
    assert any(e.agent == "Strategy Review" for e in report.errors)
