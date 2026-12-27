"""Agent 6: looks for mistakes in the strategy before anyone reads it.

The strategy agent sees only the extracted findings. If a product was missed during
extraction, it may wrongly conclude that a brand lacks a feature. This agent goes
back to the collected pages, so it needs no new web searches:

1. Code checks that model numbers and prices in each point appear in the findings,
   and marks points that rely on something not being found.
2. Code searches every collected page for text that could prove a point wrong.
3. The LLM judges each point against the findings and that text.
4. Fixed rules: contradicted points are removed, weak ones get a visible note and
   cannot be high priority.
"""

import logging
import re
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import ContextThreadPoolExecutor

from agents.common import squash
from models.drafts import ReviewDraft
from models.schemas import (
    AgentEvent,
    AgentStatus,
    Finding,
    Insight,
    PointVerdict,
    Recommendation,
    RejectedPoint,
    ResearchRequest,
    Source,
    StrategyAnalysis,
    WorkflowError,
    utc_now,
)
from prompts.review_prompt import REVIEW_SYSTEM, review_user
from services.llm_service import LLMError, ask_structured
from workflows.state import ResearchState

AGENT = "Strategy Review"
MAX_POINTS_PER_CALL = 12
MAX_PARALLEL_CALLS = 4
MAX_PASSAGES_PER_POINT = 14
MAX_PASSAGES_PER_PAGE = 3
PASSAGE_CHARS = 450
NOT_CHECKED = "Not checked"
NOT_FOUND_NOTE = (
    "Relies on something not being found, which does not prove it is missing. "
    "Check the maker's specifications first"
)
# "no Pioneer finding lists HDMI", "was not found", "does not mention", "every output found is 4V"
ABSENCE = re.compile(
    r"\bno (?:[\w-]+ ){0,3}(?:findings?|evidence|equivalent)\b"
    r"|\b(?:not|never|neither)\b[^.]{0,20}\b(?:found|mentioned|listed|shown|documented)\b"
    r"|\b(?:do|does|did) not (?:\w+ )?(?:appear|mention|list|show)\b"
    r"|\bevery [^.]{0,40}\bfound\b",
    re.IGNORECASE,
)
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
logger = logging.getLogger(__name__)

TEXTS = {
    "brand_comparison": "Brand comparison",
    "pricing_analysis": "Pricing analysis",
    "positioning_analysis": "Positioning analysis",
}
LISTS = {
    "competitive_advantages": "Competitive advantage",
    "feature_gaps": "Feature gap",
    "innovation_opportunities": "Innovation opportunity",
    "competitive_threats": "Competitive threat",
    "recommendations": "Recommendation",
}
SWOT_LISTS = {
    "strengths": "Strength",
    "weaknesses": "Weakness",
    "opportunities": "Opportunity",
    "threats": "Threat",
}


@dataclass
class Point:
    """One statement to review, and what the review decided."""

    section: str
    place: str  # the field of the strategy that it came from
    text: str
    item: Insight | None = None
    verdict: PointVerdict | None = None
    notes: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Passage:
    source_id: str
    text: str


def review_strategy(state: ResearchState, llm: BaseChatModel) -> dict:
    strategy, findings = state["strategy"], state["findings"]
    points = collect_points(strategy)
    logger.info("Reviewing %d strategy points against the collected pages", len(points))

    errors = judge_points(points, findings, state["sources"], state["request"], llm)
    for point in points:
        if unknown := details_not_found(point.text, findings):
            point.notes.append(f"Not in the checked facts: {', '.join(unknown)}")
        if point.item and not point.notes and ABSENCE.search(point.text):
            point.notes.append(NOT_FOUND_NOTE)
    reviewed = apply_review(strategy, points)

    noted = sum(bool(p.notes) and p.verdict is not PointVerdict.CONTRADICTED for p in points)
    message = (
        f"{len(points)} points reviewed, {len(reviewed.rejected)} removed, {noted} with a note"
    )
    all_failed = all(p.verdict is None for p in points)
    return {
        "strategy": reviewed,
        "errors": errors,
        "events": [
            AgentEvent(
                agent=AGENT,
                status=AgentStatus.FAILED if all_failed else AgentStatus.COMPLETED,
                message=message,
            )
        ],
    }


def collect_points(strategy: StrategyAnalysis) -> list[Point]:
    points = [Point(title, name, getattr(strategy, name)) for name, title in TEXTS.items()]
    for owner, names in ((strategy, LISTS), (strategy.swot, SWOT_LISTS)):
        for name, title in names.items():
            points += [
                Point(title, name, f"{item.statement} Reason: {item.rationale}", item)
                for item in getattr(owner, name)
            ]
    return points


# --- Step 1: model numbers and prices ----------------------------------------


def details_not_found(text: str, findings: list[Finding]) -> list[str]:
    """Model numbers and prices in `text` that no finding mentions."""
    claims = " ".join(f"{f.claim} {' '.join(f.issues)}" for f in findings)
    known_text = squash(claims)
    models = re.findall(r"\b[A-Z]{2,}-?[A-Z]*\d{3,}[A-Z0-9]*\b", text)
    missing = [m for m in models if squash(m) not in known_text]

    known_amounts = {_number(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", claims)}
    # "costs $50 more" is a calculated difference, not a price from a page.
    difference = r"(?!\s*(?:more|less|cheaper|lower|higher|below|above|gap|difference|apart))"
    for amount in re.findall(rf"(?:\$|USD )(\d[\d,]*(?:\.\d+)?)(?![\d.,]*\d){difference}", text):
        value = _number(amount)
        # Accept rounding: $400 for a price of 399.99.
        if not any(abs(value - known) < 1 for known in known_amounts):
            missing.append(f"${amount}")
    return list(dict.fromkeys(missing))


def _number(text: str) -> float:
    return float(text.replace(",", ""))


# --- Step 2: find text that could prove a point wrong --------------------------


def find_passages(terms: list[str], company: str, sources: dict[str, Source]) -> list[Passage]:
    """Search all pages for the terms. Passages about the main company come first,
    because wrong claims about what it lacks do the most harm."""
    wanted = [words for term in terms if (words := _words(term))]
    brand = next(iter(re.findall(r"\w+", company.lower())), "")
    ranked = []
    for source_id, source in sources.items():
        found = []
        for text in _split_page(source):
            words = _words(text)
            matched = sum(term <= words for term in wanted)
            if matched:
                about_company = brand in text.lower()
                found.append((about_company, matched, Passage(source_id, text)))
        found.sort(key=lambda f: f[:2], reverse=True)
        ranked += found[:MAX_PASSAGES_PER_PAGE]
    ranked.sort(key=lambda f: f[:2], reverse=True)
    unique = {squash(p.text): p for _, _, p in reversed(ranked)}
    return list(reversed(unique.values()))[:MAX_PASSAGES_PER_POINT]


def _words(text: str) -> set[str]:
    """Lower-case words without a plural 's', so "inputs" matches "input"."""
    return {
        w.removesuffix("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+", text.lower())
    }


def _split_page(source: Source) -> list[str]:
    """Cut a page into short passages, each starting with the page title and the
    heading above it. Without them, "second camera input" has no product name."""
    passages, heading, current = [], "", ""

    def close() -> None:
        if current:
            passages.append(" > ".join(p for p in (source.title, heading, current) if p))

    for line in re.split(r"\n+|(?<=[.!?])\s+", source.excerpt):
        line = " ".join(line.split())[:PASSAGE_CHARS]
        if line.startswith("#"):
            close()
            heading, current = line.strip("# "), ""
        elif len(current) + len(line) > PASSAGE_CHARS:
            close()
            current = line
        else:
            current = f"{current} {line}".strip()
    close()
    return passages


# --- Step 3: the LLM judges each point ----------------------------------------


def judge_points(
    points: list[Point],
    findings: list[Finding],
    sources: dict[str, Source],
    request: ResearchRequest,
    llm: BaseChatModel,
) -> list[WorkflowError]:
    """Fill in the verdict of each point. Returns the errors of failed batches."""
    batches = [
        points[i : i + MAX_POINTS_PER_CALL] for i in range(0, len(points), MAX_POINTS_PER_CALL)
    ]

    def run(batch: list[Point]) -> WorkflowError | None:
        try:
            _judge_batch(batch, findings, sources, request, llm)
        except LLMError as error:
            return WorkflowError(agent=AGENT, message=str(error))
        return None

    with ContextThreadPoolExecutor(max_workers=MAX_PARALLEL_CALLS) as pool:
        errors = [error for error in pool.map(run, batches) if error]
    for point in points:
        if point.verdict is None:
            point.notes.append(NOT_CHECKED)
    return errors


def _judge_batch(
    batch: list[Point],
    findings: list[Finding],
    sources: dict[str, Source],
    request: ResearchRequest,
    llm: BaseChatModel,
) -> None:
    passages = list(
        dict.fromkeys(
            passage
            for point in batch
            if point.item
            for passage in find_passages(point.item.search_terms, request.company, sources)
        )
    )
    draft = ask_structured(
        llm,
        ReviewDraft,
        REVIEW_SYSTEM,
        review_user(
            request,
            findings,
            [f"{p.section}: {p.text}" for p in batch],
            [p.text for p in passages],
            utc_now().date(),
        ),
    )
    for item in draft.verdicts:
        if not 1 <= item.point_number <= len(batch):
            continue
        point = batch[item.point_number - 1]
        cited = [findings[n - 1] for n in item.finding_numbers if 1 <= n <= len(findings)]
        ids = [i for finding in cited for i in finding.source_ids]
        ids += [passages[n - 1].source_id for n in item.passage_numbers if 1 <= n <= len(passages)]
        point.evidence = list(dict.fromkeys(ids))
        point.verdict = item.verdict
        reason = item.reason.strip()
        # Removing a point needs evidence, just like making one.
        if item.verdict is PointVerdict.CONTRADICTED and not point.evidence:
            point.verdict = PointVerdict.WEAK
        if point.verdict is not PointVerdict.HOLDS:
            point.notes.append(reason or "The evidence only partly supports this")


# --- Step 4: apply the verdicts -------------------------------------------------


def apply_review(strategy: StrategyAnalysis, points: list[Point]) -> StrategyAnalysis:
    kept: dict[str, list[Insight]] = {name: [] for name in (*LISTS, *SWOT_LISTS)}
    rejected: list[RejectedPoint] = []
    text_notes: dict[str, str] = {}
    for point in points:
        note = "; ".join(point.notes) or None
        if point.item is None:  # a summary paragraph: warn beside it, never cut it
            if note:
                text_notes[point.place] = note
        elif point.verdict is PointVerdict.CONTRADICTED:
            rejected.append(
                RejectedPoint(
                    section=point.section,
                    statement=point.item.statement,
                    reason=note or "",
                    source_ids=point.evidence,
                )
            )
        else:
            kept[point.place].append(_with_note(point.item, note))
    kept["recommendations"].sort(key=lambda r: PRIORITY_ORDER[r.priority])
    return strategy.model_copy(
        update={name: kept[name] for name in LISTS}
        | {
            "swot": strategy.swot.model_copy(update={name: kept[name] for name in SWOT_LISTS}),
            "rejected": rejected,
            "text_notes": text_notes,
        }
    )


def _with_note(item: Insight, note: str | None) -> Insight:
    changes: dict = {"review_note": note}
    if note and isinstance(item, Recommendation) and item.priority == "high":
        changes["priority"] = "medium"
        changes["review_note"] = f"{note} (lowered from high priority)"
    return item.model_copy(update=changes)
