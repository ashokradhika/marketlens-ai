"""Agent 7: what customers praise, complain about and ask for.

The LLM only finds and sorts comments. Every comment needs an exact quote, and code
deletes quotes that are not on the page. Code also does all the counting, so the
numbers in the report are real quotes and not an impression.

Most review pages were already collected by the research workers. This agent reads
them again and adds a few searches for the main products.
"""

import logging
import re
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import ContextThreadPoolExecutor

from agents.common import domain_of, is_on_domain, mentions, squash
from agents.web_research import classify, is_excluded
from models.drafts import SentimentDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    BrandSentiment,
    CustomerReview,
    Product,
    ResearchRequest,
    ReviewComment,
    Source,
    SourceType,
    WorkflowError,
)
from prompts.sentiment_prompt import SENTIMENT_SYSTEM, sentiment_user
from services.llm_service import LLMError, ask_structured
from tools.search_provider import SearchQuery, SearchService
from workflows.state import ResearchState, merge_sources

AGENT = "Customer Sentiment"
SEARCHES_PER_BRAND = 2
MAX_PAGES_PER_BRAND = 8
MAX_PARALLEL_BRANDS = 4
REVIEW_PAGE_CHARS = 15_000  # reviews come after the product details, so read further
SHORTEST_QUOTE = 12  # letters and digits; shorter text could match anywhere
logger = logging.getLogger(__name__)

# Words that suggest a customer is speaking. Used only to choose which pages to read.
SIGNS = re.compile(
    r"\bI (?:bought|installed|love|hate|returned|had|have had|purchased|wish)\b"
    r"|out of 5 stars|verified (?:purchase|buyer)|customer reviews?|\bmy (?:car|truck|jeep)\b",
    re.IGNORECASE,
)


# People go to these sites to complain, so they would make a brand look worse than
# rivals whose complaint page was not found.
COMPLAINT_SITES = ("bbb.org", "complaintsboard.com", "pissedconsumer.com", "ripoffreport.com")
# Country endings that international companies also use as ordinary addresses.
# Sites for another region that have neither a country ending nor a country folder.
REGION_HOST = re.compile(r"-(?:mea|asia|europe|africa|latin)\.com$")
GENERIC_ENDINGS = {"us", "io", "co", "tv", "me", "ai", "cc", "ly", "fm", "gg", "to"}
UNITED_STATES = {"unitedstates", "us", "usa", "unitedstatesofamerica"}


def analyze_sentiment(state: ResearchState, llm: BaseChatModel, search: SearchService) -> dict:
    request = state["request"]
    brands = [request.company, *(c.name for c in state["competitors"])]

    def run(brand: str) -> dict:
        products = [p for p in state["validated_products"] if p.brand == brand]
        try:
            rivals = [b for b in brands if b != brand]
            return analyze_brand(
                brand, rivals, products, state["sources"], request, llm, search
            )
        except Exception as error:  # one broken brand must not stop the others
            return _failed(brand, f"Unexpected {type(error).__name__}: {error}", 0)

    with ContextThreadPoolExecutor(max_workers=MAX_PARALLEL_BRANDS) as pool:
        results = list(pool.map(run, brands))

    sources: dict[str, Source] = {}
    for result in results:
        sources = merge_sources(sources, result.get("sources", {}))
    return {
        "sentiment": remove_shared_quotes([r["sentiment"] for r in results if "sentiment" in r]),
        "sources": sources,
        "errors": [e for r in results for e in r["errors"]],
        "events": [e for r in results for e in r["events"]],
    }


def analyze_brand(
    brand: str,
    rivals: list[str],
    products: list[Product],
    known: dict[str, Source],
    request: ResearchRequest,
    llm: BaseChatModel,
    search: SearchService,
) -> dict:
    found: dict[str, Source] = {}
    errors: list[WorkflowError] = []
    calls = 0
    for text in build_queries(brand, products, request):
        logger.info("%s | searching: %s", brand, text)
        outcome = search.search(SearchQuery(text, max_chars=REVIEW_PAGE_CHARS))
        calls += outcome.calls
        errors += [WorkflowError(agent=AGENT, brand=brand, message=m) for m in outcome.errors]
        for source in outcome.sources:
            if not is_excluded(source, request.excluded_topics):
                label = classify(source, None, brand)
                labelled = source.model_copy(update={"source_type": label})
                found = merge_sources(found, {source.source_id: labelled})

    pages = choose_pages(brand, rivals, merge_sources(known, found), request.geography)
    reviews: list[CustomerReview] = []
    dropped = 0
    if pages:
        try:
            draft = ask_structured(
                llm, SentimentDraft, SENTIMENT_SYSTEM, sentiment_user(brand, request, pages)
            )
        except LLMError as error:
            return _failed(brand, str(error), calls, errors)
        reviews, dropped = build_reviews(brand, draft, pages)

    # Keep only new pages that customers wrote on, not every search result.
    used = {review.source_id for review in reviews}
    kept = {
        page.source_id: page.model_copy(update={"source_type": SourceType.CUSTOMER_REVIEW})
        if page.source_type is SourceType.OTHER
        else page
        for page in pages
        if page.source_id in used
    }
    message = f"{len(reviews)} customer reviews on {len(used)} pages, {dropped} quotes dropped"
    return {
        "sentiment": BrandSentiment(brand=brand, reviews=reviews),
        "sources": kept,
        "errors": errors,
        "events": [
            AgentEvent(
                agent=AGENT,
                brand=brand,
                status=AgentStatus.COMPLETED,
                message=message,
                search_calls=calls,
            )
        ],
    }


def build_queries(brand: str, products: list[Product], request: ResearchRequest) -> list[str]:
    """Search for the products with the most sources: those are the best known."""
    known = sorted(products, key=lambda p: len(p.source_ids), reverse=True)
    names = [p.label for p in known if p.model_number][:SEARCHES_PER_BRAND]
    queries = [f"{name} customer reviews" for name in names]
    if len(queries) < SEARCHES_PER_BRAND:
        queries.append(f"{brand} {request.category} owner reviews problems")
    return queries


def choose_pages(
    brand: str, rivals: list[str], sources: dict[str, Source], market: str
) -> list[Source]:
    """The pages about this brand where customers seem to speak the most.

    A page named after a rival is skipped, even if it mentions this brand: its reviews
    are about the rival's product.
    """
    own = squash(_short_name(brand))
    others = [squash(_short_name(rival)) for rival in rivals]
    scored = []
    for source in sources.values():
        if any(is_on_domain(source.url, s) for s in COMPLAINT_SITES) or is_foreign(source, market):
            continue
        signs = len(SIGNS.findall(source.excerpt))
        name = squash(f"{source.title} {source.url}")
        if not signs or (own not in name and any(other in name for other in others)):
            continue
        if "review" in f"{source.title} {source.url}".lower():
            signs += 2
        if signs >= 2 and mentions(source, _short_name(brand)):
            scored.append((signs, source))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [source for _, source in scored[:MAX_PAGES_PER_BRAND]]


def is_foreign(source: Source, market: str) -> bool:
    """True for another country's site, such as sony.cl or sony.com/en-eg/.

    Only used for the United States, where local sites rarely have a country ending.
    """
    if squash(market) not in UNITED_STATES:
        return False
    ending = (domain_of(source.url) or "").rsplit(".", 1)[-1]
    locale = re.search(r"/([a-z]{2})[-_]([a-z]{2})(?:/|$)", source.url.lower())
    if locale and locale[2] != "us":
        return True
    host = urlsplit(source.url).hostname or ""
    if REGION_HOST.search(host) or re.match(r"(?:de|fr|es|it|uk|ca|au|jp)\.", host):
        return True
    return len(ending) == 2 and ending not in GENERIC_ENDINGS


def _short_name(brand: str) -> str:
    """Customers write "Pioneer", not "Pioneer Electronics"."""
    return brand.split()[0]


def build_reviews(
    brand: str, draft: SentimentDraft, pages: list[Source]
) -> tuple[list[CustomerReview], int]:
    """Keep comments whose quote is on the page. Returns the reviews and how many
    quotes were dropped. A review copied to several shops is counted once."""
    texts = [squash(page.excerpt) for page in pages]
    seen: set[str] = set()
    reviews, dropped = [], 0
    for item in draft.reviews:
        if not 1 <= item.source_number <= len(pages):
            dropped += len(item.comments)
            continue
        page, text = pages[item.source_number - 1], texts[item.source_number - 1]
        comments, repeated = [], False
        for comment in item.comments:
            quote = squash(comment.quote)
            if len(quote) < SHORTEST_QUOTE or quote not in text:
                dropped += 1
            elif quote in seen:
                repeated = True
            else:
                seen.add(quote)
                comments.append(
                    ReviewComment(
                        theme=comment.theme,
                        kind=comment.kind,
                        summary=comment.summary,
                        quote=comment.quote,
                    )
                )
        if comments and not repeated:
            product = item.product.strip()
            reviews.append(
                CustomerReview(
                    product=product if product and mentions(page, product) else None,
                    source_id=page.source_id,
                    comments=comments,
                )
            )
    return reviews, dropped


def remove_shared_quotes(items: list[BrandSentiment]) -> list[BrandSentiment]:
    """A quote listed under two brands cannot be about both, so trust neither."""
    owners: dict[str, set[str]] = {}
    for item in items:
        for review in item.reviews:
            for comment in review.comments:
                owners.setdefault(squash(comment.quote), set()).add(item.brand)
    cleaned = []
    for item in items:
        reviews = []
        for review in item.reviews:
            comments = [c for c in review.comments if len(owners[squash(c.quote)]) == 1]
            if comments:
                reviews.append(review.model_copy(update={"comments": comments}))
        cleaned.append(item.model_copy(update={"reviews": reviews}))
    return cleaned


def _failed(
    brand: str, message: str, calls: int, errors: list[WorkflowError] | None = None
) -> dict:
    return {
        "errors": [*(errors or []), WorkflowError(agent=AGENT, brand=brand, message=message)],
        "events": [
            AgentEvent(
                agent=AGENT,
                brand=brand,
                status=AgentStatus.FAILED,
                message=message,
                search_calls=calls,
            )
        ],
    }
