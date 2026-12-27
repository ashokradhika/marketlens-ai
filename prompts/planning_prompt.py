from datetime import date

from models.schemas import ResearchRequest

PLANNING_SYSTEM = """You plan web research for a competitive intelligence team.

Write search queries of 4 to 12 words, the way an expert would type them.

discovery_queries: 4 queries to find direct competitors of the company in this
category and market. Cover comparisons, buyer guides, retailers and brand rankings.
Make one of them find the company's own official website for this market.
If a query needs a year, use the current one.

brand_queries: 6 queries that will be reused for every brand so the comparison is
fair. Each must contain the placeholder {brand} and must not name a real brand.
Name the market in the "web" queries (for example "US") so that results are not
from other countries. Aim at the category's main current products.
- 1 of kind "official": the product range on the manufacturer's own website
- 4 of kind "web": technical specifications (name the features that matter in this
  category), current prices, authorized retailers, and customer reviews
- 1 of kind "news": recent launches and announcements"""


def planning_user(request: ResearchRequest, today: date) -> str:
    return (
        f"Today: {today}\nCompany: {request.company}\nCategory: {request.category}\n"
        f"Market: {request.geography}\nOut of scope: {', '.join(request.excluded_topics) or 'none'}"
    )
