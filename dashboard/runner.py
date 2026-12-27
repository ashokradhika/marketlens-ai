"""Runs live research in the background so the dashboard stays usable.

Streamlit reruns app.py from top to bottom on every click, so a job lasting
minutes needs its own thread. The page only reads this object to show progress.
Everything recorded here comes from LangGraph; nothing is simulated.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread

import httpx

from config.settings import ConfigurationError, Settings
from models.schemas import AgentEvent, FinalReport, ResearchRequest, SearchProviderName
from services import report_service
from services.llm_service import (
    UsageCounter,
    check_model_supports_structured_output,
    create_llm,
)
from tools.search_provider import SearchService, create_search_service
from workflows.research_graph import build_graph
from workflows.state import new_state

logger = logging.getLogger(__name__)

STEP_NAMES = {
    "plan": "Plan the research",
    "discover": "Find competitors",
    "create_tasks": "Assign research tasks",
    "worker": "Research and extract facts",
    "validate": "Check the evidence",
    "create_retry_tasks": "Plan extra research",
    "sentiment": "Read customer reviews",
    "strategy": "Analyze strategy",
    "review": "Review the strategy",
    "report": "Compile the report",
}


@dataclass
class Step:
    name: str
    brand: str | None = None
    started: float = field(default_factory=time.monotonic)
    seconds: float | None = None  # filled when the step ends
    failed: bool = False

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started if self.seconds is None else self.seconds


class ResearchRun:
    """One live run. The thread writes to it, the page reads from it."""

    def __init__(
        self,
        request: ResearchRequest,
        settings: Settings,
        model: str,
        providers: list[SearchProviderName],
    ):
        self.request = request
        self.settings = settings
        self.model = model
        self.providers = providers
        self.steps: dict[str, Step] = {}
        self.events: list[AgentEvent] = []
        self.report: FinalReport | None = None
        self.saved_as: Path | None = None
        self.error: str | None = None
        self.stopped = False
        self.started = time.monotonic()
        self._search: SearchService | None = None
        self._stop = Event()
        self._thread = Thread(target=self._work, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def request_stop(self) -> None:
        """Takes effect when the current step ends: a paid call cannot be undone."""
        self._stop.set()

    def wait(self, seconds: float) -> None:
        self._thread.join(seconds)

    @property
    def active(self) -> bool:
        return self._thread.is_alive()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    @property
    def search_calls(self) -> int:
        return self._search.calls if self._search else 0

    def _work(self) -> None:
        try:
            self._research()
        except ConfigurationError as error:
            self.error = str(error)
        except httpx.HTTPError as error:
            self.error = f"Could not reach OpenRouter ({type(error).__name__}). Try again."
        except Exception as error:  # show it on the page instead of losing it
            logger.exception("Research run failed")
            self.error = f"The run failed: {type(error).__name__}: {error}"

    def _research(self) -> None:
        self._search = create_search_service(self.settings, self.providers)
        usage = UsageCounter()
        llm = create_llm(self.settings, self.model, usage)
        check_model_supports_structured_output(self.model)

        graph = build_graph(llm, self._search, self.settings.max_research_retries)
        # "tasks" says when each step starts and ends, "updates" what it returned.
        stream = graph.stream(new_state(self.request), stream_mode=["tasks", "updates"])
        for kind, data in stream:
            if kind == "tasks":
                self._track(data)
            else:
                for changes in data.values():
                    self.events.extend(changes.get("events", []))
                    self.report = changes.get("report") or self.report
            if self._stop.is_set() and self.report is None:
                stream.close()
                self.stopped = True
                return
        if self.report:
            used = usage.summary(self.model)
            self.report = self.report.model_copy(update={"usage": used})
            _, self.saved_as = report_service.save_report(
                self.report, report_service.REPORTS_DIR
            )

    def _track(self, task: dict) -> None:
        if "input" in task:  # the step is starting
            data = task["input"]
            work = data.get("task") if isinstance(data, dict) else None
            name = STEP_NAMES.get(task["name"], task["name"])
            self.steps[task["id"]] = Step(name, work.brand if work else None)
        elif step := self.steps.get(task["id"]):
            step.seconds = step.elapsed
            step.failed = bool(task.get("error"))


class RunManager:
    """Holds the current run. Only one at a time, so credits are not spent twice.

    It lives outside the browser session: refreshing the page does not lose a run.
    """

    def __init__(self):
        self.current: ResearchRun | None = None
        self._lock = Lock()

    def start(self, run: ResearchRun) -> bool:
        with self._lock:
            if self.current and self.current.active:
                return False
            self.current = run
            run.start()
            return True
