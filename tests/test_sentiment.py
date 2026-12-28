"""Customer reviews. The key rule: no quote that is not on the page."""

import pytest

from agents.customer_sentiment import (
    build_reviews,
    choose_pages,
    is_foreign,
    remove_shared_quotes,
)
from models.drafts import CommentDraft, CustomerReviewDraft, SentimentDraft
from models.schemas import (
    BrandSentiment,
    CommentKind,
    CustomerReview,
    ReviewComment,
    ReviewTheme,
    SourceType,
)
from services.report_service import to_markdown
from services.sentiment_service import reviews_by_product, sample_note, theme_counts, top_themes
from tests.fakes import FakeProvider, page
from tests.test_dashboard import DEMO
from tests.test_workflow import REQUEST, fake_llm, respond, run
from tools.search_provider import SearchError

REVIEWS = page(
    "https://shop.example/reviews",
    'I bought this Acme X-100 in May. "Bluetooth drops every ten minutes." My truck is loud. '
    "I love the bright screen!",
    "Acme X-100 customer reviews",
)


def comment(quote="Bluetooth drops every ten minutes", kind="complaint", theme="connectivity"):
    return CommentDraft(theme=theme, kind=kind, summary="Drops", quote=quote)


def draft(*reviews, product="X-100", source_number=1):
    return SentimentDraft(
        reviews=[
            CustomerReviewDraft(source_number=source_number, product=product, comments=list(r))
            for r in reviews
        ]
    )


def test_invented_quote_is_dropped():
    reviews, dropped = build_reviews(
        "Acme", draft([comment(), comment("It caught fire in my car")]), [REVIEWS]
    )
    assert [c.quote for c in reviews[0].comments] == ["Bluetooth drops every ten minutes"]
    assert dropped == 1


def test_quote_must_be_on_the_cited_page_and_not_tiny():
    other = page("https://other.example/", "Nothing to see")
    assert build_reviews("Acme", draft([comment()], source_number=2), [REVIEWS, other]) == ([], 1)
    assert build_reviews("Acme", draft([comment()], source_number=9), [REVIEWS]) == ([], 1)
    assert build_reviews("Acme", draft([comment("I")]), [REVIEWS]) == ([], 1)


def test_review_copied_to_two_shops_counts_once():
    copy = page("https://copy.example/", REVIEWS.excerpt)
    items = draft([comment()]).reviews + draft([comment()], source_number=2).reviews
    reviews, dropped = build_reviews("Acme", SentimentDraft(reviews=items), [REVIEWS, copy])
    assert len(reviews) == 1 and dropped == 0


def test_unknown_product_is_not_guessed():
    reviews, _ = build_reviews("Acme", draft([comment()], product="Z-999"), [REVIEWS])
    assert reviews[0].product is None


def test_customers_are_counted_not_comments():
    reviews, _ = build_reviews(
        "Acme",
        draft([comment(), comment("My truck is loud."), comment("I love the bright screen", "praise", "screen")]),
        [REVIEWS],
    )  # fmt: skip
    item = BrandSentiment(brand="Acme", reviews=reviews)
    assert theme_counts(item)[ReviewTheme.CONNECTIVITY][CommentKind.COMPLAINT] == 1
    assert top_themes(item, CommentKind.PRAISE) == "screen (1)"
    assert sample_note(item) == "Very small sample"
    assert list(theme_counts(item)) == [ReviewTheme.CONNECTIVITY, ReviewTheme.SCREEN]  # tie: A to Z


def test_only_pages_where_customers_speak_are_read():
    specs = page("https://acme.example/x100", "Acme X-100: 6.8 inch screen")
    rival = page("https://shop.example/bolt", "I bought it. I love it. My car.", "Bolt reviews")
    sources = {s.source_id: s for s in (specs, rival, REVIEWS)}
    assert choose_pages("Acme Audio", ["Bolt"], sources, "United States") == [REVIEWS]


def test_rival_review_page_is_skipped_even_if_it_mentions_the_brand():
    text = "I bought this after my Acme broke. I love it."
    rival = page("https://shop.example/bolt/reviews", text, "Bolt B-200 reviews")
    guide = page("https://guide.example/best", text, "Best receivers, with reviews")
    sources = {s.source_id: s for s in (rival, guide)}
    assert choose_pages("Acme", ["Bolt"], sources, "United States") == [guide]


def test_quote_under_two_brands_is_removed_from_both():
    reviews, _ = build_reviews("Acme", draft([comment()]), [REVIEWS])
    items = [BrandSentiment(brand=b, reviews=reviews) for b in ("Acme", "Bolt")]
    assert all(item.reviews == [] for item in remove_shared_quotes(items))


def with_reviews(changes=None, provider=respond):
    request = REQUEST.model_copy(update={"customer_sentiment": True})
    return run(fake_llm(changes), FakeProvider(provider), request=request)["report"]


def find_reviews(query):
    if "review" in query.text and query.text.startswith("Acme"):
        assert query.max_chars > 6000
        return [REVIEWS]
    return respond(query)


def test_full_run_with_reviews():
    report = with_reviews({SentimentDraft: draft([comment()])}, find_reviews)
    acme, bolt = report.sentiment
    assert len(acme.reviews) == 1 and bolt.reviews == []
    assert report.sources[acme.reviews[0].source_id].source_type is SourceType.CUSTOMER_REVIEW
    text = to_markdown(report)
    assert "Bluetooth drops every ten minutes" in text and "not a survey" in text


def test_review_failure_does_not_stop_the_report():
    def no_reviews(query):
        if "review" in query.text:
            raise SearchError("down")
        return find_reviews(query)

    report = with_reviews({SentimentDraft: RuntimeError("down")}, no_reviews)
    assert report.strategy and any(e.agent == "Customer Sentiment" for e in report.errors)


def test_reviews_can_be_switched_off():
    report = run(fake_llm(), FakeProvider(respond))["report"]
    assert report.sentiment is None and "## Customer reviews" not in to_markdown(report)


def test_demo_quotes_are_on_their_pages():
    for item in DEMO.sentiment:
        for review in item.reviews:
            assert all(c.quote in DEMO.sources[review.source_id].excerpt for c in review.comments)


def test_complaint_sites_are_not_used():
    bbb = page("https://www.bbb.org/acme/reviews", REVIEWS.excerpt, "Acme reviews")
    sources = {s.source_id: s for s in (bbb, REVIEWS)}
    assert choose_pages("Acme", [], sources, "United States") == [REVIEWS]


@pytest.mark.parametrize(
    ("url", "foreign"),
    [
        ("https://www.acme.cl/x", True),
        ("https://acme.co.nz/x", True),
        ("https://www.acme.com/en-eg/x", True),
        ("https://www.acme.com/en-us/x", False),
        ("https://shop.com/reviews/x", False),
        ("https://acme.io/x", False),
        ("https://www.acme-mea.com/en/x", True),
        ("https://de.acme.com/x", True),
        ("https://shop.acme.com/x", False),
    ],
)
def test_foreign_sites(url, foreign):
    assert is_foreign(page(url), "United States") is foreign
    assert not is_foreign(page(url), "Chile")


def test_review_limit_is_shown():
    full = BrandSentiment.model_construct(brand="Acme", reviews=[None] * 30)
    assert "30-review limit" in sample_note(full)


def test_reviews_are_grouped_by_product_with_the_top_theme_first():
    def customer(product, *comments):
        made = [ReviewComment(theme=t, kind=k, summary="s", quote="q") for t, k in comments]
        return CustomerReview(product=product, source_id="S1", comments=made)

    sound, screen, other = ("sound", "praise"), ("screen", "praise"), ("other", "praise")
    item = BrandSentiment(
        brand="Acme",
        reviews=[
            customer(None, other),
            customer("X-100", other, other, screen),
            customer("Acme X100", other, sound, sound),
            customer("X-100", sound, ("screen", "complaint")),
        ],
    )
    first, unknown = reviews_by_product(item)
    assert (first.product, len(first.reviews), unknown.product) == ("X-100", 3, None)
    praise = first.themes(CommentKind.PRAISE)
    assert [(g.theme.value, g.customers) for g in praise] == [
        ("sound", 2), ("screen", 1), ("other", 2)
    ]  # fmt: skip
    assert len(praise[0].comments) == 3  # one customer made two comments
    assert first.customers(CommentKind.COMPLAINT) == 1
