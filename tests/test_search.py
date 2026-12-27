import json
from datetime import timedelta

import httpx
import pytest
import requests
from tavily.errors import InvalidAPIKeyError, UsageLimitExceededError

from config.settings import ConfigurationError, load_settings
from models.schemas import SearchProviderName, utc_now
from tests.fakes import FakeProvider, page
from tools import search_provider
from tools.context_search import ContextDevSearch
from tools.exa_search import ExaSearch
from tools.search_provider import (
    MAX_EXCERPT_CHARS,
    SearchAccountError,
    SearchError,
    SearchQuery,
    SearchRateLimitError,
    SearchService,
    create_search_service,
    parse_date,
)
from tools.tavily_search import TavilySearch


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(search_provider, "RATE_LIMIT_WAIT_SECONDS", 0)


def failing(error):
    def respond(query):
        raise error

    return respond


def tavily_with(monkeypatch, result):
    """A TavilySearch whose client returns `result` and records the options."""
    provider, seen = TavilySearch("fake-key"), {}

    def fake_search(text, **options):
        seen.update(options, text=text)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(provider._client, "search", fake_search)
    return provider, seen


def test_tavily_response_is_normalized(monkeypatch):
    provider, options = tavily_with(
        monkeypatch,
        {
            "results": [
                {
                    "title": "News",
                    "url": "https://example.com/n",
                    "content": "snippet",
                    "raw_content": "x" * 10_000,
                    "published_date": "Tue, 01 Dec 2026 10:00:00 GMT",
                },
                {"title": "Bad link", "url": "not a link", "content": "text"},
                {"title": "Empty", "url": "https://example.com/e", "content": None},
            ]
        },
    )
    [source] = provider.search(
        SearchQuery("q", topic="news", news_days=30, include_domains=("example.com",))
    )
    assert source.excerpt.startswith("snippet")
    assert len(source.excerpt) == MAX_EXCERPT_CHARS
    assert source.published_date.isoformat() == "2026-12-01"
    assert options["search_depth"] == "basic"  # the 1-credit option
    assert options["start_date"] == (utc_now().date() - timedelta(days=30)).isoformat()
    assert options["include_domains"] == ["example.com"]


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (UsageLimitExceededError("x"), SearchRateLimitError),
        (InvalidAPIKeyError("x"), SearchAccountError),
        (requests.ConnectionError("x"), SearchError),
    ],
)
def test_tavily_errors_are_translated(monkeypatch, raised, expected):
    provider, _ = tavily_with(monkeypatch, raised)
    with pytest.raises(expected):
        provider.search(SearchQuery("q"))


def test_duplicate_pages_and_old_news_are_removed():
    today = utc_now().date()
    provider = FakeProvider(
        lambda q: [
            page("https://example.com/a", published_date=today),
            page("https://www.example.com/a/?utm_source=x", published_date=today),
            page("https://example.com/old", published_date=today - timedelta(days=60)),
            page("https://example.com/undated"),
        ]
    )
    outcome = SearchService([provider], 10).search(SearchQuery("q", topic="news", news_days=30))
    assert [s.url for s in outcome.sources] == [
        "https://example.com/a",
        "https://example.com/undated",
    ]


def test_search_limit_is_enforced():
    provider = FakeProvider(lambda q: [page()])
    service = SearchService([provider], max_calls=2)
    outcomes = [service.search(SearchQuery("q")) for _ in range(3)]
    assert len(provider.queries) == service.calls == 2
    assert outcomes[2].sources == [] and "limit" in outcomes[2].errors[0]


def test_falls_back_and_stops_using_a_rejected_key():
    bad = FakeProvider(failing(SearchAccountError("rejected")))
    good = FakeProvider(lambda q: [page()], name=SearchProviderName.EXA)
    service = SearchService([bad, good], 10)
    assert service.search(SearchQuery("one")).sources
    assert service.search(SearchQuery("two")).sources
    assert len(bad.queries) == 1


def test_rate_limit_is_retried_once():
    answers = iter([SearchRateLimitError("slow down"), None])

    def respond(query):
        if error := next(answers):
            raise error
        return [page()]

    outcome = SearchService([FakeProvider(respond)], 10).search(SearchQuery("q"))
    assert outcome.sources and outcome.calls == 2


def test_dates_in_unknown_formats_become_none():
    assert parse_date("2026-12-01T10:00:00Z").isoformat() == "2026-12-01"
    assert parse_date("last week") is None
    assert parse_date(None) is None


def test_discovery_combines_all_providers_but_research_uses_one():
    first = FakeProvider(lambda q: [page("https://a.example"), page("https://b.example")])
    second = FakeProvider(
        lambda q: [page("https://b.example"), page("https://c.example")],
        name=SearchProviderName.EXA,
    )
    service = SearchService([first, second], 10)
    assert len(service.search(SearchQuery("q"), use_all=True).sources) == 3
    assert len(service.search(SearchQuery("q")).sources) == 2
    assert len(second.queries) == 1


def test_service_uses_the_configured_or_chosen_providers():
    settings = load_settings({"EXA_API_KEY": "k", "CONTEXT_DEV_API_KEY": "k"})
    names = [p.name for p in create_search_service(settings)._providers]
    assert names == ["exa", "context_dev"]
    chosen = create_search_service(settings, [SearchProviderName.CONTEXT_DEV])
    assert [p.name for p in chosen._providers] == ["context_dev"]
    with pytest.raises(ConfigurationError, match="tavily"):
        create_search_service(settings, [SearchProviderName.TAVILY])


# --- Exa ---


def exa_response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    return response


def test_exa_request_and_response(monkeypatch):
    """Replaces only the network layer, so Exa's own library code is exercised."""
    sent = {}

    def fake_send(self, request, **kwargs):
        sent.update(json.loads(request.body))
        result = {"id": "1", "url": "https://example.com/x", "title": "X", "text": "y" * 9000,
                  "publishedDate": "2026-12-01T00:00:00.000Z"}  # fmt: skip
        return exa_response(200, {"requestId": "r", "results": [result]})

    monkeypatch.setattr(requests.Session, "send", fake_send)
    [source] = ExaSearch("k").search(
        SearchQuery("q", topic="news", news_days=30, include_domains=("example.com",))
    )
    assert (source.provider, len(source.excerpt)) == ("exa", MAX_EXCERPT_CHARS)
    assert source.published_date.isoformat() == "2026-12-01"
    assert (sent["category"], sent["includeDomains"]) == ("news", ["example.com"])
    assert sent["startPublishedDate"] == (utc_now().date() - timedelta(days=30)).isoformat()


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, SearchRateLimitError), (401, SearchAccountError), (500, SearchError)],
)
def test_exa_errors_are_translated(monkeypatch, status, expected):
    monkeypatch.setattr(
        requests.Session, "send", lambda self, request, **kw: exa_response(status, {"error": "x"})
    )
    with pytest.raises(SearchError) as caught:
        ExaSearch("k").search(SearchQuery("q"))
    assert type(caught.value) is expected


# --- Context.dev ---


def context_with(status, body, sent=None):
    def handle(request):
        if sent is not None:
            sent.update(json.loads(request.content))
        return httpx.Response(status, json=body)

    return ContextDevSearch("k", http_client=httpx.Client(transport=httpx.MockTransport(handle)))


def test_context_dev_request_and_response():
    sent = {}
    result = {"title": "X", "url": "https://example.com/x", "description": "About",
              "entities": [], "highlights": ["Costs $400"],
              "published_at": "2026-12-01T00:00:00Z"}  # fmt: skip
    provider = context_with(200, {"request_id": "r", "results": [result]}, sent)
    [source] = provider.search(
        SearchQuery("q", topic="news", news_days=30, include_domains=("example.com",))
    )
    assert source.excerpt == "About\n\nCosts $400"
    assert source.published_date.isoformat() == "2026-12-01"
    assert sent["index"]["id"] == "news"
    assert sent["index"]["highlights"] == {"maxCharacters": MAX_EXCERPT_CHARS}
    assert sent["index"]["includeDomains"] == ["example.com"]
    assert sent["index"]["date"]["from"] == (utc_now().date() - timedelta(days=30)).isoformat()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, SearchRateLimitError),
        (401, SearchAccountError),
        (402, SearchAccountError),
        (500, SearchError),
    ],
)
def test_context_dev_errors_are_translated(status, expected):
    with pytest.raises(SearchError) as caught:
        context_with(status, {"message": "x"}).search(SearchQuery("q"))
    assert type(caught.value) is expected
