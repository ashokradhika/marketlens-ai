"""Tavily search: converts Tavily's responses into our Source objects."""

import requests
from pydantic import ValidationError
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    UsageLimitExceededError,
)
from tavily.errors import TimeoutError as TavilyTimeoutError

from models.schemas import SearchProviderName, Source, SourceType
from tools.search_provider import (
    SearchAccountError,
    SearchError,
    SearchProvider,
    SearchQuery,
    SearchRateLimitError,
    parse_date,
)


class TavilySearch(SearchProvider):
    name = SearchProviderName.TAVILY

    def __init__(self, api_key: str, timeout_seconds: int = 60):
        self._client = TavilyClient(api_key=api_key)
        self._timeout = timeout_seconds

    def search(self, query: SearchQuery) -> list[Source]:
        options = {
            "search_depth": "basic",  # 1 credit; "advanced" costs 2
            "topic": query.topic,
            "max_results": query.max_results,
            "include_raw_content": "markdown",
            "timeout": self._timeout,
        }
        if query.start_date:
            options["start_date"] = query.start_date.isoformat()
        if query.include_domains:
            options["include_domains"] = list(query.include_domains)

        try:
            response = self._client.search(query.text, **options)
        except UsageLimitExceededError as error:
            raise SearchRateLimitError("too many requests") from error
        except InvalidAPIKeyError as error:
            raise SearchAccountError("the API key was rejected") from error
        except ForbiddenError as error:
            raise SearchAccountError("access refused or plan limit reached") from error
        except BadRequestError as error:
            raise SearchError(f"request rejected: {error}") from error
        except TavilyTimeoutError as error:
            raise SearchError("timed out") from error
        except (requests.RequestException, ValueError) as error:
            raise SearchError(f"request failed ({type(error).__name__})") from error

        sources = [_to_source(item, query) for item in response.get("results", [])]
        return [source for source in sources if source is not None]


def _to_source(item: dict, query: SearchQuery) -> Source | None:
    # `content` is the passage matching the query; `raw_content` is the page.
    snippet = item.get("content") or ""
    page = item.get("raw_content") or ""
    excerpt = f"{snippet}\n\n{page}".strip()[: query.max_chars]
    if not excerpt:
        return None
    try:
        return Source(
            title=item.get("title") or "Untitled",
            url=item.get("url") or "",
            provider=SearchProviderName.TAVILY,
            excerpt=excerpt,
            source_type=SourceType.NEWS if query.topic == "news" else SourceType.OTHER,
            published_date=parse_date(item.get("published_date")),
        )
    except ValidationError:
        return None  # not a usable web link
