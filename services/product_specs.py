"""Reads the size, power and impedance of products without a screen.

A head unit has a screen. A subwoofer or speaker does not: its inches are the size
of the speaker. Its power and impedance are part of the collected audio text, for
example "600 W RMS, 1200 W peak, dual 4-ohm voice coils".
"""

import re
from collections.abc import Iterable

from agents.common import domain_of, squash
from models.schemas import FeatureSupport, Product, Source

# "12-inch", "10 inch", "8in", '19"'. Not the 9 in "6x9" or the 2 in "6-1/2".
INCHES = re.compile(
    r"(?<![\w./-])(\d{1,2}(?:\.\d+)?)[\s-]?(?:inch(?:es)?\b|in\b|[\"”″])", re.IGNORECASE
)

WATTS = r"(?:\d[\d,]*\s*-\s*)?(\d[\d,]*)\s*(?:w|watts?)"  # for a range, the upper value
# Some makers call RMS power "nominal". Peak and max power are never used.
# In "Peak Power Handling 1200 watts RMS Power Handling 350 watts", RMS belongs to the 350.
RMS_AFTER = re.compile(
    r"(?<![\d,])(?<!peak power handling )(?<!peak power )(?<!peak )"
    rf"{WATTS}\s+(?:rms|nominal)\b(?!\s+power(?:\s+handling)?:?\s*\d)", re.IGNORECASE
)
RMS_BEFORE = re.compile(
    rf"\brms\s+(?:power\s+)?(?:handling\s+)?{WATTS}\b(?!\s*(?:peak|max))", re.IGNORECASE
)
OHMS = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d+)?)[\s-]*(?:dvc\s+|svc\s+)?(?:ohms?\b|Ω)", re.IGNORECASE)
COILS = {
    "Dual": re.compile(r"\bdvc\b|\bdual\b[^,;]{0,12}(?:ohm|Ω|voice coil)", re.IGNORECASE),
    "Single": re.compile(r"\bsvc\b|\bsingle\b[^,;]{0,12}(?:ohm|Ω|voice coil)", re.IGNORECASE),
}


def has_screens(products: Iterable[Product]) -> bool:
    """True if any product shows signs of a screen, such as a display type or CarPlay."""
    return any(
        p.display_type
        or p.apple_carplay != FeatureSupport.UNKNOWN
        or p.android_auto != FeatureSupport.UNKNOWN
        for p in products
    )


def size_inches(product: Product, screens: bool) -> float | None:
    """The screen size, or for products without screens the size in the name."""
    if screens:
        return product.screen_size_inches
    match = INCHES.search(product.name)
    return float(match[1]) if match else product.screen_size_inches


def rms_watts(product: Product) -> float | None:
    return _watts([product.audio_specifications or "", product.name])


def impedance(product: Product) -> str | None:
    """For example "Dual 4 ohm", or "2 ohm" if the number of voice coils is not stated."""
    return _impedance([product.name, product.audio_specifications or ""])


def _watts(texts: list[str]) -> float | None:
    for text in texts:
        if match := RMS_AFTER.search(text) or RMS_BEFORE.search(text):
            return float(match[1].replace(",", ""))
    return None


def _impedance(texts: list[str]) -> str | None:
    ohms = next((m[1] for text in texts if (m := OHMS.search(text))), None)
    if ohms is None:
        return None
    coils = next((n for text in texts for n, sign in COILS.items() if sign.search(text)), None)
    return f"{coils} {ohms} ohm" if coils else f"{ohms} ohm"


# --- Features: True, False, or None when the text does not say ------------------

HIGH_POWER_WATTS = 500
AMPLIFIED = re.compile(
    r"\bamplified\b|\b(?:built-in|integrated|internal)\b[^,;]{0,30}\bamp(?:lifier)?\b", re.IGNORECASE
)
PASSIVE = re.compile(r"\bpassive\b", re.IGNORECASE)
SHALLOW = re.compile(r"\b(?:shallow|slim|thin[- ](?:mount|line))\b", re.IGNORECASE)
# "for sealed enclosures" means that the buyer has to supply the box.
NO_BOX = re.compile(
    r"\bfor (?:sealed|ported) enclosures?\b|\bnon-enclosed\b|\bcomponent (?:car )?subwoofer\b",
    re.IGNORECASE,
)
BOX = re.compile(r"\bpre-?loaded\b|\benclosure\b|\benclosed\b|\bsealed box design\b", re.IGNORECASE)


def _text(product: Product) -> str:
    return f"{product.name}; {product.audio_specifications or ''}"


def built_in_amplifier(product: Product) -> bool | None:
    if AMPLIFIED.search(_text(product)):
        return True
    return False if PASSIVE.search(_text(product)) else None


def shallow_mount(product: Product) -> bool | None:
    return True if SHALLOW.search(_text(product)) else None


def includes_enclosure(product: Product) -> bool | None:
    if NO_BOX.search(_text(product)):
        return False
    return True if BOX.search(_text(product)) else None


def dual_voice_coils(product: Product) -> bool | None:
    texts = (product.name, product.audio_specifications or "")
    coils = next((n for text in texts for n, sign in COILS.items() if sign.search(text)), None)
    return None if coils is None else coils == "Dual"


def high_power(product: Product) -> bool | None:
    watts = rms_watts(product)
    return None if watts is None else watts >= HIGH_POWER_WATTS


# --- Do the collected pages agree? ---------------------------------------------

PASSAGE_CHARS = 220
# Signs that the text about one product has ended and another listing begins.
NEXT_LISTING = re.compile(
    r"#{2,}|\[\.{3}\]|[$•|]|quick shop|brand new|pre-owned|-{4,}", re.IGNORECASE
)
MODEL_LIKE = re.compile(r"(?=[\w-]*\d)(?=[\w-]*[a-z])[\w]+(?:-[\w]+)*", re.IGNORECASE)
NOT_A_MODEL = re.compile(r"[\d.,-]+(?:w|watts?|ohms?|in|inch|hz|khz|db|mm|cm|lbs?|v|x\d+)", re.IGNORECASE)


# People chatting are not a source of specifications.
FORUM = re.compile(r"forum|/threads?/|/member|reddit\.|facebook\.|instagram\.|youtube\.", re.IGNORECASE)


def spec_conflicts(product: Product, sources: dict[str, Source]) -> dict[str, str]:
    """Where a collected page gives another power or impedance than the report shows."""
    model = product.model_number or ""
    if len(squash(model)) < 5:
        return {}
    power, ohms = rms_watts(product), impedance(product)
    other_power: dict[str, None] = {}
    other_ohms: dict[str, None] = {}
    for source in sources.values():
        if FORUM.search(source.url):
            continue
        for text in _passages(model, source.excerpt):
            found_power, found_ohms = _watts([text]), _impedance([text])
            if power and found_power and abs(power - found_power) > 0.01 * power:
                other_power[f"{domain_of(source.url)} says {found_power:,.0f} W RMS"] = None
            if ohms and found_ohms and not _same_impedance(ohms, found_ohms):
                other_ohms[f"{domain_of(source.url)} says {found_ohms}"] = None
    conflicts = {}
    if other_power:
        conflicts["Power"] = f"shown as {power:,.0f} W RMS, but {', '.join(other_power)}"
    if other_ohms:
        conflicts["Impedance"] = f"shown as {ohms}, but {', '.join(other_ohms)}"
    return conflicts


def _passages(model: str, page: str) -> list[str]:
    """The text right after each mention of the model, up to the next listing or model."""
    text = re.sub(r"\]\([^)]*\)", " ", page)  # link addresses
    text = " ".join(text.split())
    found = []
    # T1S1-10 must not match T1S1-10P.
    for match in re.finditer(rf"(?<![\w-]){re.escape(model)}(?!\w|-\w)", text, re.IGNORECASE):
        passage = text[match.end() : match.end() + PASSAGE_CHARS]
        if end := NEXT_LISTING.search(passage):
            passage = passage[: end.start()]
        for word in MODEL_LIKE.finditer(passage):
            is_other = len(word[0]) >= 5 and sum(c.isdigit() for c in word[0]) >= 2
            if is_other and squash(word[0]) != squash(model) and not NOT_A_MODEL.fullmatch(word[0]):
                passage = passage[: word.start()]
                break
        found.append(passage)
    return found


def _same_impedance(first: str, second: str) -> bool:
    """True if both can describe one product.

    Two 4 ohm coils can be wired to 2 or 8 ohm, so "Dual 4 ohm" and a plain "2 ohm"
    do not disagree.
    """
    *coils_a, ohms_a, _ = first.split()
    *coils_b, ohms_b, _ = second.split()
    if coils_a and coils_b:
        return coils_a == coils_b and float(ohms_a) == float(ohms_b)
    ratio = float(ohms_a) / float(ohms_b)
    return ratio == 1 or ("Dual" in coils_a + coils_b and ratio in (0.5, 2))
