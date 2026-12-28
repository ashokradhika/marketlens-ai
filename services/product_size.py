"""Decides whether "inches" means a screen or the product itself.

A head unit has a screen. A subwoofer or speaker does not: its inches are the size
of the speaker, which shops usually put in the product name.
"""

import re

from models.schemas import FeatureSupport, FinalReport, Product

# "12-inch", "10 inch", "8in", '19"'. Not the 9 in "6x9" or the 2 in "6-1/2".
INCHES = re.compile(
    r"(?<![\w./-])(\d{1,2}(?:\.\d+)?)[\s-]?(?:inch(?:es)?\b|in\b|[\"”″])", re.IGNORECASE
)


def has_screens(report: FinalReport) -> bool:
    """True if any product shows signs of a screen, such as a display type or CarPlay."""
    return any(
        p.display_type
        or p.apple_carplay != FeatureSupport.UNKNOWN
        or p.android_auto != FeatureSupport.UNKNOWN
        for p in report.products
    )


def size_inches(product: Product, screens: bool) -> float | None:
    """The screen size, or for products without screens the size in the name."""
    if screens:
        return product.screen_size_inches
    match = INCHES.search(product.name)
    return float(match[1]) if match else product.screen_size_inches
