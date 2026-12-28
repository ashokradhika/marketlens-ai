"""Agent 4: checks every extracted fact against the pages it cites.

1. Code turns the extracted data into short claims.
2. The LLM judges each claim against the cited pages only.
3. Code removes unsupported facts, looks for conflicting prices and sets the
   confidence level, using fixed rules that are easy to explain and test.
4. The LLM suggests what is still missing. The graph decides whether to retry.
"""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import ContextThreadPoolExecutor

from agents.common import cited_sources, domain_of, ids, squash
from models.drafts import GapReviewDraft, ValidationDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    ClaimCheck,
    CompanyProfile,
    Confidence,
    Development,
    FeatureSupport,
    Finding,
    PricePoint,
    PriceType,
    Product,
    RejectedClaim,
    ResearchGap,
    ResearchRequest,
    Source,
    SourceType,
    Verdict,
    WorkflowError,
    utc_now,
)
from prompts.validation_prompt import GAP_SYSTEM, VALIDATION_SYSTEM, gap_user, validation_user
from services.llm_service import LLMError, ask_structured
from services.product_specs import has_screens, spec_conflicts
from workflows.state import ResearchState

AGENT = "Evidence Validation"
MAX_CLAIMS_PER_CALL = 60
MAX_PARALLEL_CALLS = 4
MAX_GAPS_PER_BRAND = 2
OLD_SOURCE_DAYS = 540
UNUSUALLY_LOW = 0.5  # below half of another price for the same product
logger = logging.getLogger(__name__)

PRODUCT_FIELDS = {
    "apple_carplay": "Apple CarPlay",
    "android_auto": "Android Auto",
    "bluetooth": "Bluetooth",
    "gps_navigation": "built-in GPS navigation",
    "screen_size_inches": "screen size in inches",
    "display_type": "display type",
    "wireless_connectivity": "wireless connectivity",
    "audio_specifications": "audio specifications",
    "camera_support": "camera support",
    "warranty": "warranty",
    "release_date": "release date",
}
PROFILE_FIELDS = {
    "overview": "overview",
    "target_customers": "target customers",
    "market_positioning": "market positioning",
}


@dataclass(frozen=True)
class Claim:
    brand: str
    owner: str  # which product, development or profile the claim belongs to
    field: str
    text: str
    source_ids: tuple[str, ...]

    @property
    def key(self) -> str:
        """Includes the sources, so a claim is re-checked if new evidence arrives."""
        return "|".join((self.owner, self.field, self.text, *sorted(self.source_ids)))


def validate_evidence(state: ResearchState, llm: BaseChatModel) -> dict:
    request, sources = state["request"], state["sources"]
    products = list(state["products"].values())
    profiles = list(state["profiles"].values())
    developments = merge_duplicate_news(list(state["developments"].values()))
    claims = build_claims(profiles, products, developments, request.geography)

    unchecked = [c for c in claims if c.key not in state["claim_checks"]]
    logger.info("Checking %d claims against their sources", len(unchecked))
    new_checks, errors = check_claims(unchecked, sources, request, llm)
    checks = state["claim_checks"] | new_checks

    products = [p for p in (_apply_to_product(p, claims, checks) for p in products) if p]
    kept = {p.key for p in products}
    findings, rejected = build_findings(claims, checks, products, sources)
    findings = [f for f in findings if f.subject is None or f.subject in kept]
    rejected_keys = {
        (c.owner, c.field) for c in claims if _verdict(c, checks) is Verdict.UNSUPPORTED
    }
    profiles = [_apply_to_profile(p, rejected_keys) for p in profiles]
    developments = [d for d in developments if (_news_owner(d), "news") not in rejected_keys]

    logger.info("Reviewing what is still missing")
    brands = [request.company, *(c.name for c in state["competitors"])]
    gaps: list[ResearchGap] = []
    try:
        draft = ask_structured(
            llm,
            GapReviewDraft,
            GAP_SYSTEM,
            gap_user(request, summarize(brands, products), state["past_queries"]),
        )
        gaps = select_gaps(draft, brands, state["past_queries"])
    except LLMError as error:
        errors.append(WorkflowError(agent=AGENT, message=f"Gap review failed: {error}"))

    message = (
        f"{len(findings)} findings kept, {len(rejected)} rejected, {len(gaps)} gaps to research"
    )
    return {
        "claim_checks": new_checks,
        "validated_profiles": profiles,
        "validated_products": products,
        "validated_developments": developments,
        "findings": findings,
        "rejected": rejected,
        "gaps": gaps,
        "errors": errors,
        "events": [
            AgentEvent(
                agent=AGENT,
                status=AgentStatus.FAILED if unchecked and not new_checks else AgentStatus.COMPLETED,
                message=message,
            )
        ],
    }


# --- Step 1: turn data into claims -------------------------------------------


def build_claims(
    profiles: list[CompanyProfile],
    products: list[Product],
    developments: list[Development],
    market: str,
) -> list[Claim]:
    claims = []
    for p in profiles:
        owner, cited = _profile_owner(p), tuple(p.source_ids)
        for name, label in PROFILE_FIELDS.items():
            if value := getattr(p, name):
                claims.append(Claim(p.brand, owner, name, f"{p.brand} {label}: {value}", cited))
        for item in p.key_differentiators:
            text = f"{p.brand} key differentiator: {item}"
            claims.append(Claim(p.brand, owner, _item_field(item), text, cited))

    for p in products:
        cited = tuple(p.source_ids)
        claims.append(Claim(p.brand, p.key, "market", f"{p.label} is sold in {market}", cited))
        for name, label in PRODUCT_FIELDS.items():
            value = getattr(p, name)
            if value is None or value is FeatureSupport.UNKNOWN:
                continue
            claims.append(Claim(p.brand, p.key, name, f"{p.label}, {label}: {value}", cited))
        for price in p.prices:
            text = f"{p.label}, {describe_price(price)}"
            claims.append(Claim(p.brand, p.key, _price_field(price), text, tuple(price.source_ids)))

    for d in developments:
        when = f" ({d.event_date})" if d.event_date else ""
        text = f"{d.brand} news{when}: {d.headline}. {d.summary}"
        claims.append(Claim(d.brand, _news_owner(d), "news", text, tuple(d.source_ids)))
    return claims


def describe_price(price: PricePoint) -> str:
    label = "MSRP" if price.price_type is PriceType.MSRP else f"{price.price_type.value} price"
    seller = f" at {price.retailer}" if price.retailer else ""
    return f"{label} {price.currency} {price.amount:,.2f}{seller}"


def _price_field(price: PricePoint) -> str:
    return f"price {describe_price(price)}"


def _item_field(item: str) -> str:
    return f"item {item}"


def _profile_owner(profile: CompanyProfile) -> str:
    return f"profile|{squash(profile.brand)}"


def _news_owner(development: Development) -> str:
    return f"news|{squash(development.brand)}|{squash(development.headline)}"


# --- Step 2: the LLM judges each claim ----------------------------------------


def check_claims(
    claims: list[Claim], sources: dict[str, Source], request: ResearchRequest, llm: BaseChatModel
) -> tuple[dict[str, ClaimCheck], list[WorkflowError]]:
    """Check claims brand by brand, several brands at the same time."""
    by_brand: dict[str, list[Claim]] = defaultdict(list)
    for claim in claims:
        by_brand[claim.brand].append(claim)
    batches = [
        group[i : i + MAX_CLAIMS_PER_CALL]
        for group in by_brand.values()
        for i in range(0, len(group), MAX_CLAIMS_PER_CALL)
    ]
    checks: dict[str, ClaimCheck] = {}
    errors: list[WorkflowError] = []

    def run(batch: list[Claim]) -> dict[str, ClaimCheck] | WorkflowError:
        try:
            return _check_batch(batch, sources, request, llm)
        except LLMError as error:
            return WorkflowError(agent=AGENT, brand=batch[0].brand, message=str(error))

    with ContextThreadPoolExecutor(max_workers=MAX_PARALLEL_CALLS) as pool:
        for result in pool.map(run, batches):
            if isinstance(result, WorkflowError):
                errors.append(result)
            else:
                checks |= result
    return checks, errors


def _check_batch(
    batch: list[Claim], sources: dict[str, Source], request: ResearchRequest, llm: BaseChatModel
) -> dict[str, ClaimCheck]:
    cited = dict.fromkeys(i for claim in batch for i in claim.source_ids)
    pages = [sources[i] for i in cited if i in sources]
    draft = ask_structured(
        llm,
        ValidationDraft,
        VALIDATION_SYSTEM,
        validation_user(
            batch[0].brand, [c.text for c in batch], request, pages, utc_now().date()
        ),
    )
    checks = {}
    for item in draft.verdicts:
        if not 1 <= item.claim_number <= len(batch):
            continue
        claim = batch[item.claim_number - 1]
        # Only pages the claim already cites can count as its evidence.
        support = [i for i in ids(cited_sources(item.source_numbers, pages)) if i in claim.source_ids]
        verdict = item.verdict
        reason = item.reason.strip()
        if verdict is Verdict.SUPPORTED and not support:
            verdict, reason = Verdict.PARTIAL, "The checker did not name a supporting source"
        checks[claim.key] = ClaimCheck(verdict=verdict, source_ids=support, reason=reason)
    return checks


# --- Step 3: apply the verdicts ------------------------------------------------


def _verdict(claim: Claim, checks: dict[str, ClaimCheck]) -> Verdict | None:
    check = checks.get(claim.key)
    return check.verdict if check else None


def _apply_to_product(
    product: Product, claims: list[Claim], checks: dict[str, ClaimCheck]
) -> Product | None:
    """Blank out unsupported details. Remove products from another market."""
    bad = {
        c.field
        for c in claims
        if c.owner == product.key and _verdict(c, checks) is Verdict.UNSUPPORTED
    }
    if "market" in bad:
        return None
    changes: dict = {
        name: FeatureSupport.UNKNOWN
        if isinstance(getattr(product, name), FeatureSupport)
        else None
        for name in PRODUCT_FIELDS
        if name in bad
    }
    changes["prices"] = [p for p in product.prices if _price_field(p) not in bad]
    return product.model_copy(update=changes)


def _apply_to_profile(profile: CompanyProfile, bad: set[tuple[str, str]]) -> CompanyProfile:
    owner = _profile_owner(profile)
    changes: dict = {name: None for name in PROFILE_FIELDS if (owner, name) in bad}
    changes["key_differentiators"] = [
        item for item in profile.key_differentiators if (owner, _item_field(item)) not in bad
    ]
    return profile.model_copy(update=changes)


def build_findings(
    claims: list[Claim],
    checks: dict[str, ClaimCheck],
    products: list[Product],
    sources: dict[str, Source],
) -> tuple[list[Finding], list[RejectedClaim]]:
    issues_by_product = {p.key: price_issues(p) | p.conflicts for p in products}
    if not has_screens(products):
        for p in products:
            if found := spec_conflicts(p, sources):
                text = "; ".join(f"{name} {detail}" for name, detail in found.items())
                issues_by_product[p.key] |= {"audio_specifications": f"Sources disagree: {text}"}
    findings, rejected = [], []
    for claim in claims:
        check = checks.get(claim.key)
        if check and check.verdict is Verdict.UNSUPPORTED:
            reason = check.reason or "Not stated in the cited source"
            rejected.append(RejectedClaim(claim=claim.text, brand=claim.brand, reason=reason))
            continue
        if claim.field == "market":
            continue  # used for filtering only
        issues = []
        if check is None:
            issues.append("Not checked")
        elif check.verdict is Verdict.PARTIAL:
            issues.append(check.reason or "Only partly supported")
        if issue := issues_by_product.get(claim.owner, {}).get(claim.field):
            issues.append(issue)
        evidence = list(check.source_ids) if check and check.source_ids else list(claim.source_ids)
        pages = [sources[i] for i in evidence if i in sources]
        if not claim.owner.startswith("news|") and _all_old(pages):
            issues.append("Source is more than 18 months old")
        is_product = not claim.owner.startswith(("news|", "profile|"))
        findings.append(
            Finding(
                claim=claim.text,
                brand=claim.brand,
                subject=claim.owner if is_product else None,
                confidence=confidence(check, issues, pages),
                source_ids=evidence,
                issues=issues,
            )
        )
    return findings, rejected


def confidence(check: ClaimCheck | None, issues: list[str], pages: list[Source]) -> Confidence:
    """Low: unchecked or partly supported. Medium: an issue, or one ordinary site.
    High: supported by the manufacturer or by two independent sites."""
    if check is None or check.verdict is not Verdict.SUPPORTED:
        return Confidence.LOW
    is_official = any(p.source_type is SourceType.MANUFACTURER for p in pages)
    sites = {domain_of(p.url) for p in pages}
    if issues or not (is_official or len(sites) >= 2):
        return Confidence.MEDIUM
    return Confidence.HIGH


def price_issues(product: Product) -> dict[str, str]:
    """Find prices that cannot all be right. Different shops may differ freely."""
    issues = {}
    for price in product.prices:
        same_currency = [
            p for p in product.prices if p.currency == price.currency and p is not price
        ]
        conflicting = [
            p
            for p in same_currency
            if p.price_type is price.price_type
            and abs(p.amount - price.amount) > 0.01 * price.amount
            and (
                price.price_type is PriceType.MSRP
                or seller_key(p, product.brand) == seller_key(price, product.brand)
            )
        ]
        highest = max((p.amount for p in same_currency), default=0)
        if conflicting:
            others = ", ".join(sorted({f"{p.currency} {p.amount:,.2f}" for p in conflicting}))
            issues[_price_field(price)] = f"Conflicts with another listed price: {others}"
        elif price.amount < UNUSUALLY_LOW * highest:
            issues[_price_field(price)] = "Unusually low compared with other prices found"
    return issues


def seller_key(price: PricePoint, brand: str) -> str:
    """The brand's own shop gets one name, however the LLM spelled it."""
    name = squash(price.retailer or "")
    is_own_shop = name.startswith(squash(brand)) and "refurb" not in name
    return squash(brand) if is_own_shop else name


def _all_old(pages: list[Source]) -> bool:
    today = utc_now().date()
    return bool(pages) and all(
        p.published_date and (today - p.published_date).days > OLD_SOURCE_DAYS for p in pages
    )


def merge_duplicate_news(developments: list[Development]) -> list[Development]:
    """Combine reports of the same event, keeping every source."""
    unique: list[Development] = []
    for item in developments:
        for index, other in enumerate(unique):
            if _same_news(item, other):
                combined = list(dict.fromkeys(other.source_ids + item.source_ids))
                unique[index] = other.model_copy(update={"source_ids": combined})
                break
        else:
            unique.append(item)
    return unique


def _same_news(a: Development, b: Development) -> bool:
    if a.brand != b.brand or a.kind != b.kind:
        return False
    words_a, words_b = (set(re.findall(r"[a-z0-9]+", d.headline.lower())) for d in (a, b))
    models_a, models_b = ({w for w in words if _is_model(w)} for words in (words_a, words_b))
    if models_a and models_b:
        return bool(models_a & models_b)
    return len(words_a & words_b) >= 0.6 * len(words_a | words_b)


def _is_model(word: str) -> bool:
    return len(word) >= 5 and any(c.isdigit() for c in word) and any(c.isalpha() for c in word)


# --- Step 4: decide what is still missing -------------------------------------


def summarize(brands: list[str], products: list[Product]) -> str:
    """A short table of what is known and unknown, for the gap review."""
    lines = []
    for brand in brands:
        lines.append(f"{brand}:")
        own = [p for p in products if p.brand == brand]
        for p in own:
            known = [
                f"{label}: {value}"
                for name, label in PRODUCT_FIELDS.items()
                if (value := getattr(p, name)) is not None and value is not FeatureSupport.UNKNOWN
            ]
            prices = ", ".join(describe_price(price) for price in p.prices) or "NO PRICE"
            # Short details are enough here, and keep the prompt cheap.
            lines.append(f"- {p.name} | {prices} | " + "; ".join(k[:80] for k in known))
        if not own:
            lines.append("- no products found")
    return "\n".join(lines)


def select_gaps(
    draft: GapReviewDraft, brands: list[str], past_queries: list[str]
) -> list[ResearchGap]:
    names = {squash(b): b for b in brands}
    used = {squash(q) for q in past_queries}
    per_brand: dict[str, int] = defaultdict(int)
    gaps = []
    for item in draft.gaps:
        brand, query = names.get(squash(item.brand)), item.suggested_query.strip()
        if not brand or not query or squash(query) in used or per_brand[brand] >= MAX_GAPS_PER_BRAND:
            continue
        used.add(squash(query))
        per_brand[brand] += 1
        gaps.append(ResearchGap(brand=brand, missing=item.missing, suggested_query=query))
    return gaps
