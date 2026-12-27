"""Exa search: converts Exa's responses into our Source objects."""

import re

import requests
from exa_py import Exa
from pydantic import ValidationError

from models.schemas import SearchProviderName, Source, SourceType
from tools.search_provider import (
    SearchAccountError,
    SearchError,
    SearchProvider,
    SearchQuery,
    SearchRateLimitError,
    parse_date,
)


class ExaSearch(SearchProvider):
    name = SearchProviderName.EXA

    def __init__(self, api_key: str, timeout_seconds: int = 60):
        self._client = Exa(api_key=api_key, timeout=timeout_seconds)

    def search(self, query: SearchQuery) -> list[Source]:
        # Page text is included in the price for up to 10 results.
        options = {
            "num_results": query.max_results,
            "contents": {"text": {"max_characters": query.max_chars}},
        }
        if query.topic == "news":
            options["category"] = "news"
        if query.start_date:
            options["start_published_date"] = query.start_date.isoformat()
        if query.include_domains:
            options["include_domains"] = list(query.include_domains)

        try:
            response = self._client.search(query.text, **options)
        except requests.RequestException as error:
            raise SearchError(f"request failed ({type(error).__name__})") from error
        except ValueError as error:
            raise _translate(error) from error

        sources = [_to_source(item, query) for item in response.results]
        return [source for source in sources if source is not None]


def _translate(error: ValueError) -> SearchError:
    """Exa reports every HTTP problem as a ValueError with the code in its text."""
    match = re.search(r"status code (\d{3})", str(error))
    code = int(match.group(1)) if match else None
    if code == 429:
        return SearchRateLimitError("too many requests")
    if code in (401, 402, 403):
        return SearchAccountError("the API key was rejected or has no credits")
    return SearchError(f"request failed (HTTP {code})" if code else "unreadable response")


def _to_source(item, query: SearchQuery) -> Source | None:
    excerpt = (item.text or "").strip()[: query.max_chars]
    if not excerpt:
        return None
    try:
        return Source(
            title=item.title or "Untitled",
            url=item.url,
            provider=SearchProviderName.EXA,
            excerpt=excerpt,
            source_type=SourceType.NEWS if query.topic == "news" else SourceType.OTHER,
            published_date=parse_date(item.published_date),
        )
    except ValidationError:
        return None
