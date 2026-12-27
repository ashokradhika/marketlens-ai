from datetime import date

from models.schemas import ResearchRequest, Source
from prompts.sources import UNTRUSTED_RULE, format_sources

VALIDATION_SYSTEM = f"""You are a strict fact checker. Decide whether web sources support each claim.

{UNTRUSTED_RULE}

Give exactly one verdict per claim number:
- "supported": a source clearly states it about this exact product or brand.
- "partial": a source supports part of it, is unclear, or looks out of date (for
  example a price beside a sale event that is not near today's date).
- "unsupported": no source states it, a source contradicts it, or the source is
  talking about a different model.

Rules:
- Judge only from the sources, never from your own knowledge.
- Prices: the amount must belong to that model, and the label must fit: "MSRP"
  needs MSRP, list price or the maker's own regular price; "sale" needs a
  discount; "reference" is a store's comparison price.
- "is sold in <market>": "unsupported" only if the sources are clearly for another
  country. If they do not say, use "partial".
- source_numbers: the sources that support the claim, or an empty list.
- reason: under 15 words for "partial" and "unsupported", otherwise "".
"""

GAP_SYSTEM = """You review research about several brands and decide what is still missing.

The goal is a fair comparison of equivalent products. Suggest at most 2 extra
searches per brand, only where they would really improve the comparison:
1. A brand has too few current products of the same type and tier as the others.
2. A main product has no price.
3. A main product is missing a specification that buyers compare.

Do not ask for features a product type normally lacks. Use brand names exactly as
given. Name the market in each search, use 4 to 12 words, and do not repeat an
earlier search. Return an empty list if the research is good enough."""


def validation_user(
    brand: str, claims: list[str], request: ResearchRequest, sources: list[Source], today: date
) -> str:
    numbered = "\n".join(f"{n}. {claim}" for n, claim in enumerate(claims, start=1))
    return (
        f"Today: {today}\nBrand: {brand}\nMarket: {request.geography}\n\n"
        f"Claims:\n{numbered}\n\n{format_sources(sources)}"
    )


def gap_user(request: ResearchRequest, summary: str, past_queries: list[str]) -> str:
    return (
        f"Category: {request.category}\nMarket: {request.geography}\n\n"
        f"Research so far:\n{summary}\n\nEarlier searches:\n" + "\n".join(past_queries)
    )
