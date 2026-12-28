"""Reads the size, power and impedance of products without a screen.

A head unit has a screen. A subwoofer or speaker does not: its inches are the size
of the speaker. Its power and impedance are part of the collected audio text, for
example "600 W RMS, 1200 W peak, dual 4-ohm voice coils".
"""

import re

from models.schemas import FeatureSupport, FinalReport, Product

# "12-inch", "10 inch", "8in", '19"'. Not the 9 in "6x9" or the 2 in "6-1/2".
INCHES = re.compile(
    r"(?<![\w./-])(\d{1,2}(?:\.\d+)?)[\s-]?(?:inch(?:es)?\b|in\b|[\"”″])", re.IGNORECASE
)

WATTS = r"(?:\d[\d,]*\s*-\s*)?(\d[\d,]*)\s*(?:w|watts?)"  # for a range, the upper value
# Some makers call RMS power "nominal". Peak and max power are never used.
RMS_AFTER = re.compile(rf"{WATTS}\s+(?:rms|nominal)\b", re.IGNORECASE)
RMS_BEFORE = re.compile(rf"\brms\s+{WATTS}\b(?!\s*(?:peak|max))", re.IGNORECASE)
OHMS = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d+)?)[\s-]*(?:dvc\s+|svc\s+)?(?:ohms?\b|Ω)", re.IGNORECASE)
COILS = {
    "Dual": re.compile(r"\bdvc\b|\bdual\b[^,;]{0,12}(?:ohm|Ω|voice coil)", re.IGNORECASE),
    "Single": re.compile(r"\bsvc\b|\bsingle\b[^,;]{0,12}(?:ohm|Ω|voice coil)", re.IGNORECASE),
}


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


def rms_watts(product: Product) -> float | None:
    for text in (product.audio_specifications or "", product.name):
        if match := RMS_AFTER.search(text) or RMS_BEFORE.search(text):
            return float(match[1].replace(",", ""))
    return None


def impedance(product: Product) -> str | None:
    """For example "Dual 4 ohm", or "2 ohm" if the number of voice coils is not stated."""
    texts = (product.name, product.audio_specifications or "")
    ohms = next((m[1] for text in texts if (m := OHMS.search(text))), None)
    if ohms is None:
        return None
    coils = next((n for text in texts for n, sign in COILS.items() if sign.search(text)), None)
    return f"{coils} {ohms} ohm" if coils else f"{ohms} ohm"
