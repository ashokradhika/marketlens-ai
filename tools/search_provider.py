"""One common search interface, whichever search company is behind it.

Each provider (Tavily, Exa, Context.dev) only has to turn a SearchQuery
into a list of Source objects. SearchService adds what they all need:
a call limit, a retry when rate limited, fallback and duplicate removal.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from threading import Lock
from typing import Literal

from config.settings import ConfigurationError, Settings
from models.schemas import SearchProviderName, Source, utc_now

RATE_LIMIT_WAIT_SECONDS = 3
# Long pages cost LLM tokens, so keep only the start of each one.
MAX_EXCERPT_CHARS = 6000


class SearchError(Exception):
    """This search failed, but another query might work."""


class SearchRateLimitError(SearchError):
    """Too many requests: worth retrying after a short wait."""


class SearchAccountError(SearchError):
    """Bad key or no credits left: more calls to this provider are pointless."""


@dataclass(frozen=True)
class SearchQuery:
    text: str
    topic: Literal["general", "news"] = "general"
    news_days: int | None = None  # only used when topic is "news"
    include_domains: tuple[str, ...] = ()
    max_results: int = 5
    max_chars: int = MAX_EXCERPT_CHARS

    @property
    def start_date(self) -> date | None:
        if self.topic != "news" or self.news_days is None:
            return None
        return utc_now().date() - timedelta(days=self.news_days)


class SearchProvider(ABC):
    name: SearchProviderName

    @abstractmethod
    def search(self, query: SearchQuery) -> list[Source]:
        """Run one search. Raise SearchError (or a subclass) on failure."""


@dataclass
class SearchOutcome:
    sources: list[Source] = field(default_factory=list)
    calls: int = 0
    errors: list[str] = field(default_factory=list)


class SearchService:
    def __init__(self, providers: list[SearchProvider], max_calls: int):
        self._providers = providers
        self._max_calls = max_calls
        self._disabled: set[SearchProviderName] = set()
        self._lock = Lock()  # keeps the count correct while workers run in parallel
        self.calls = 0

    @property
    def has_calls_left(self) -> bool:
        return self.calls < self._max_calls

    def search(self, query: SearchQuery, use_all: bool = False) -> SearchOutcome:
        """Search with the first provider that returns results.

        With `use_all`, ask every provider and combine the results. This costs
        more, so it is used only for competitor discovery, where breadth matters.
        """
        outcome = SearchOutcome()
        found: dict[str, Source] = {}
        for provider in self._providers:
            if provider.name in self._disabled:
                continue
            for source in self._ask(provider, query, outcome):
                found.setdefault(source.source_id, source)
            if found and not use_all:
                break
        outcome.sources = list(found.values())
        if not outcome.calls and not outcome.errors:
            outcome.errors.append("No working search provider is left")
        return outcome

    def _ask(
        self, provider: SearchProvider, query: SearchQuery, outcome: SearchOutcome
    ) -> list[Source]:
        """Call one provider, retrying once if it is rate limited."""
        for attempt in range(2):
            if not self._reserve_call():
                outcome.errors.append(f"Search limit of {self._max_calls} calls reached")
                return []
            outcome.calls += 1
            try:
                return _clean(provider.search(query), query)
            except SearchRateLimitError as error:
                outcome.errors.append(f"{provider.name}: {error}")
                if attempt == 0:
                    time.sleep(RATE_LIMIT_WAIT_SECONDS)
            except SearchAccountError as error:
                self._disabled.add(provider.name)
                outcome.errors.append(f"{provider.name} disabled for this run: {error}")
                return []
            except SearchError as error:
                outcome.errors.append(f"{provider.name}: {error}")
                return []
        return []

    def _reserve_call(self) -> bool:
        with self._lock:
            if self.calls >= self._max_calls:
                return False
            self.calls += 1
            return True


def _clean(sources: list[Source], query: SearchQuery) -> list[Source]:
    """Remove repeated pages, and news known to be older than the date range."""
    unique: dict[str, Source] = {}
    for source in sources:
        too_old = (
            query.start_date and source.published_date and source.published_date < query.start_date
        )
        if not too_old:
            unique.setdefault(source.source_id, source)
    return list(unique.values())


def parse_date(value: str | None) -> date | None:
    """Read the two date styles search APIs use. Unreadable dates become None."""
    if not value:
        return None
    for parser in (datetime.fromisoformat, parsedate_to_datetime):
        try:
            return parser(value.strip()).date()
        except ValueError:
            continue
    return None


def create_search_service(
    settings: Settings, only: list[SearchProviderName] | None = None
) -> SearchService:
    """Build the service from the keys in .env, or from just the ones in `only`."""
    from tools.context_search import ContextDevSearch
    from tools.exa_search import ExaSearch
    from tools.tavily_search import TavilySearch

    available = settings.require_search()
    missing = [name for name in only or [] if name not in available]
    if missing:
        raise ConfigurationError(f"No API key in .env for: {', '.join(missing)}")

    builders = {
        SearchProviderName.TAVILY: (TavilySearch, settings.tavily_api_key),
        SearchProviderName.EXA: (ExaSearch, settings.exa_api_key),
        SearchProviderName.CONTEXT_DEV: (ContextDevSearch, settings.context_dev_api_key),
    }
    providers = []
    for name in only or available:
        provider_class, key = builders[name]
        providers.append(provider_class(key.get_secret_value(), settings.request_timeout_seconds))
    return SearchService(providers, settings.max_search_calls)
