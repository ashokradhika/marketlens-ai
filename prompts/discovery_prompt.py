from models.schemas import ResearchRequest, Source
from prompts.sources import UNTRUSTED_RULE, format_sources

DISCOVERY_SYSTEM = f"""You identify a company's direct competitors from web sources.

{UNTRUSTED_RULE}

Rules:
- Use only competitors named in the sources, and cite those sources by number.
- Only include brands that sell the requested category in the requested market.
- Do not list the company itself, retailers, or unrelated businesses.
- Score each overlap from 0 to 100 as an estimate. Use the full range: a score
  above 80 needs clear support in the sources.
- reason: one or two sentences based on the sources.
- Official websites: copy the domain from the sources. If it is not there, use "".
"""


def discovery_user(request: ResearchRequest, sources: list[Source]) -> str:
    return (
        f"Company: {request.company}\nCategory: {request.category}\nMarket: {request.geography}\n"
        f"Out of scope: {', '.join(request.excluded_topics) or 'none'}\n"
        f"List up to {request.competitor_count + 3} direct competitors.\n\n{format_sources(sources)}"
    )
