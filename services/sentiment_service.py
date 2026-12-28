"""Counts customer comments. Used by both the dashboard and the Markdown report."""

from collections import Counter
from dataclasses import dataclass, field

from agents.common import domain_of, squash
from models.schemas import (
    BrandSentiment,
    CommentKind,
    CustomerReview,
    FinalReport,
    ReviewComment,
    ReviewTheme,
)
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


@dataclass
class ThemeComments:
    theme: ReviewTheme
    customers: int = 0
    comments: list[tuple[ReviewComment, str]] = field(default_factory=list)  # with its source ID


@dataclass
class ProductReviews:
    product: str | None  # None: the customer did not say which product
    reviews: list[CustomerReview] = field(default_factory=list)

    def customers(self, kind: CommentKind) -> int:
        return sum(any(c.kind == kind for c in review.comments) for review in self.reviews)

    def themes(self, kind: CommentKind) -> list[ThemeComments]:
        """The comments of one kind, with the most mentioned theme first."""
        groups: dict[ReviewTheme, ThemeComments] = {}
        for review in self.reviews:
            chosen = [c for c in review.comments if c.kind == kind]
            for theme in dict.fromkeys(c.theme for c in chosen):
                group = groups.setdefault(theme, ThemeComments(theme))
                group.customers += 1
                group.comments += [(c, review.source_id) for c in chosen if c.theme == theme]
        # "Other" says little, so it comes after themes with a name.
        return sorted(
            groups.values(),
            key=lambda g: (g.theme == ReviewTheme.OTHER, -g.customers, g.theme.value),
        )


def reviews_by_product(item: BrandSentiment) -> list[ProductReviews]:
    """One entry per product, most reviewed first. 'XAV-AX4000' equals 'XAVAX4000'."""
    products: dict[str, ProductReviews] = {}
    for review in item.reviews:
        key = squash(review.product or "").removeprefix(squash(item.brand))
        products.setdefault(key, ProductReviews(review.product if key else None))
        products[key].reviews.append(review)
    return sorted(products.values(), key=lambda p: (p.product is None, -len(p.reviews)))
