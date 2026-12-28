from models.schemas import ResearchRequest, Source
from prompts.sources import UNTRUSTED_RULE, format_sources

MAX_PRODUCTS = 8

EXTRACTION_SYSTEM = f"""You extract structured facts about one brand from web sources.

{UNTRUSTED_RULE}

Rules:
- Use only what the sources state. Never use your own knowledge or guess.
- Unknown text is "". Unknown features are "unknown". Use "no" only when a source
  says the feature is absent.
- For CarPlay and Android Auto use "wired and wireless", "wireless" or "wired" as
  stated, else "yes".
- Cite source numbers for every item. Each cited source must contain the fact.
- Only include products of the requested brand and category. Prefer current models
  with a model number, specifications and a price. At most {MAX_PRODUCTS} products.
- Skip products whose page is for another country's market, such as a foreign
  currency, a foreign country site, or DAB radio models when the market is the US.
- Copy model numbers exactly.
- Prices: "msrp" only if the source calls it MSRP or list price, or it is the
  manufacturer's own site. "sale" if a higher regular, crossed-out or comparable
  price is shown beside it. "reference" for a store's crossed-out or comparable
  value price that is not called MSRP; list it as its own entry. Otherwise "retail". If sources show different prices
  for a product, list all of them; never choose one.
  Skip prices of used, refurbished, pre-owned or open-box units: they are not
  comparable with new ones.
  Add one entry per price per seller. currency is a 3-letter code such as USD.
- screen_size_inches: the size of a display screen, digits only, such as "6.8". Use ""
  for products without a screen. The size of a speaker or subwoofer is not a screen
  size: put it in audio_specifications.
- audio_specifications of speakers, subwoofers and amplifiers: start with RMS power and
  impedance if stated, such as "600 W RMS, 1200 W peak, dual 4-ohm voice coils".
- Developments: dated news about this brand and category. Dates are YYYY-MM-DD,
  or "" if not stated.
"""


def extraction_user(brand: str, request: ResearchRequest, sources: list[Source]) -> str:
    return (
        f"Brand: {brand}\nCategory: {request.category}\nMarket: {request.geography}\n"
        f"Out of scope: {', '.join(request.excluded_topics) or 'none'}\n\n{format_sources(sources)}"
    )
