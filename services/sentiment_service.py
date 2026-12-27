"""Counts customer comments. Used by both the dashboard and the Markdown report."""

from collections import Counter

from agents.common import domain_of
from models.schemas import BrandSentiment, CommentKind, FinalReport, ReviewTheme
from prompts.sentiment_prompt import MAX_REVIEWS

SMALL_SAMPLE = 10
CAUTION = (
    "These are the customer comments found by a few web searches, not a survey. They do not "
    "represent all buyers: people with strong opinions write more reviews, and shops choose "
    "which reviews to show."
)


def sample_note(item: BrandSentiment) -> str:
    if not item.reviews:
        return "No reviews found"
    if len(item.reviews) >= MAX_REVIEWS:
        return f"Small sample, stopped at the {MAX_REVIEWS}-review limit"
    return "Very small sample" if len(item.reviews) < SMALL_SAMPLE else "Small sample"


def websites(item: BrandSentiment, report: FinalReport) -> list[str]:
    urls = [report.sources[r.source_id].url for r in item.reviews if r.source_id in report.sources]
    return sorted({site for url in urls if (site := domain_of(url))})


def theme_counts(item: BrandSentiment) -> dict[ReviewTheme, Counter]:
    """How many customers, not comments, made each kind of remark on each theme."""
    counts: dict[ReviewTheme, Counter] = {}
    for review in item.reviews:
        for theme, kind in {(c.theme, c.kind) for c in review.comments}:
            counts.setdefault(theme, Counter())[kind] += 1
    return dict(sorted(counts.items(), key=lambda pair: (-pair[1].total(), pair[0].value)))


def top_themes(item: BrandSentiment, kind: CommentKind, limit: int = 3) -> str:
    counts = Counter({theme: c[kind] for theme, c in theme_counts(item).items() if c[kind]})
    return ", ".join(f"{theme.value} ({n})" for theme, n in counts.most_common(limit))
