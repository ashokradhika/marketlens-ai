"""Small checks shared by the agents."""

import re
from urllib.parse import urlsplit

from models.schemas import Source


def squash(text: str) -> str:
    """Keep only letters and digits: 'DMH-W4600NEX' becomes 'dmhw4600nex'."""
    return "".join(c for c in text.lower() if c.isalnum())


def text_or_none(value: str) -> str | None:
    return value.strip() or None


def domain_of(url: str | None) -> str | None:
    """'https://www.sony.com/audio' becomes 'sony.com'."""
    if not url or not url.strip():
        return None
    url = url.strip()
    host = urlsplit(url if "://" in url else f"https://{url}").hostname
    return host.removeprefix("www.") if host and "." in host else None


def is_on_domain(url: str, domain: str | None) -> bool:
    host = domain_of(url)
    return bool(host and domain) and (host == domain or host.endswith(f".{domain}"))


def cited_sources(numbers: list[int], sources: list[Source]) -> list[Source]:
    """Convert the LLM's [1], [2] citations to sources, ignoring invalid ones."""
    return [sources[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(sources)]


def mentions(source: Source, text: str) -> bool:
    return squash(text) in squash(f"{source.title} {source.url} {source.excerpt}")


def contains_amount(source: Source, amount: float) -> bool:
    """Is this price written on the page? Handles 1,299.99 and 400 vs 400.00."""
    numbers = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", source.excerpt)
    return any(abs(float(n.replace(",", "")) - amount) < 0.005 for n in numbers)


def ids(sources: list[Source]) -> list[str]:
    return [source.source_id for source in sources]
