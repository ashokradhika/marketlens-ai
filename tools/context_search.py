"""Context.dev search: converts its responses into our Source objects."""

from context.dev import (
    APIError,
    APIStatusError,
    AuthenticationError,
    ContextDev,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import ValidationError

from models.schemas import SearchProviderName, Source, SourceType
from tools.search_provider import (
    SearchAccountError,
    SearchError,
    SearchProvider,
    SearchQuery,
    SearchRateLimitError,
)


class ContextDevSearch(SearchProvider):
    name = SearchProviderName.CONTEXT_DEV

    def __init__(self, api_key: str, timeout_seconds: int = 60, http_client=None):
        # SearchService does the retrying, so that every paid call is counted.
        self._client = ContextDev(
            api_key=api_key, timeout=timeout_seconds, max_retries=0, http_client=http_client
        )

    def search(self, query: SearchQuery) -> list[Source]:
        # Matching passages cost 1 extra credit; full pages would cost 1 per page.
        index = {
            "id": "news" if query.topic == "news" else "web",
            "highlights": {"max_characters": query.max_chars},
        }
        if query.start_date:
            index["date"] = {"from": query.start_date.isoformat()}
        if query.include_domains:
            index["include_domains"] = list(query.include_domains)

        try:
            response = self._client.search(query=query.text, index=index, limit=query.max_results)
        except RateLimitError as error:
            raise SearchRateLimitError("too many requests") from error
        except (AuthenticationError, PermissionDeniedError) as error:
            raise SearchAccountError("the API key was rejected") from error
        except APIStatusError as error:
            if error.status_code == 402:
                raise SearchAccountError("no credits left") from error
            raise SearchError(f"request failed (HTTP {error.status_code})") from error
        except APIError as error:
            raise SearchError(f"request failed ({type(error).__name__})") from error

        sources = [_to_source(item, query) for item in response.results]
        return [source for source in sources if source is not None]


def _to_source(item, query: SearchQuery) -> Source | None:
    excerpt = "\n\n".join([item.description or "", *(item.highlights or [])]).strip()
    if not excerpt:
        return None
    try:
        return Source(
            title=item.title or "Untitled",
            url=item.url,
            provider=SearchProviderName.CONTEXT_DEV,
            excerpt=excerpt[: query.max_chars],
            source_type=SourceType.NEWS if query.topic == "news" else SourceType.OTHER,
            published_date=item.published_at.date() if item.published_at else None,
        )
    except ValidationError:
        return None
