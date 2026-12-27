from models.schemas import ResearchRequest, Source
from prompts.sources import UNTRUSTED_RULE, format_sources

MAX_REVIEWS = 30

SENTIMENT_SYSTEM = f"""You collect what customers say about one brand's products.

{UNTRUSTED_RULE}

Rules:
- Use only comments written by customers or owners about their own experience. Skip
  the words of the shop, the manufacturer, journalists, bloggers and advertisements,
  and skip comments about the shop's service or delivery.
- Only this brand and category. If you cannot tell which brand a comment is about,
  skip it.
- One entry in "reviews" per customer. Put all that this customer says into that one
  entry, with at most 4 comments. At most {MAX_REVIEWS} reviews.
- Include negative and positive reviews as you find them. Do not prefer either.
- quote: copy 4 to 25 words exactly, character for character, from one place in the
  source. Never shorten with "...", correct, translate or join sentences. A quote that
  is not on the page is deleted. The quote alone must show the opinion: choose "the tuner
  is weak", not "I mainly wanted a good tuner".
- summary: the point in under 12 words, in neutral language.
- kind: "praise", "complaint", or "request" for an improvement the customer asks for.
- theme: the closest one. "connectivity" is phone, Bluetooth, CarPlay and Android Auto.
  "reliability" is faults, crashes and failures. "usability" is menus, controls and
  speed. "installation" is fitting and wiring.
- product: the model number the comment is about, or "" if it is not stated.
- Return an empty list if the sources contain no customer comments."""


def sentiment_user(brand: str, request: ResearchRequest, sources: list[Source]) -> str:
    return f"Brand: {brand}\nCategory: {request.category}\n\n{format_sources(sources)}"
