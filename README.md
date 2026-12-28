# MarketLens AI

A multi-agent competitive intelligence platform built with LangChain, LangGraph
and Streamlit. It discovers a company's competitors, researches them on the live
web, checks the evidence and writes a cited strategy report.

First use case: Pioneer Electronics, US aftermarket car multimedia receivers.

**Status: working.** The full workflow, including the strategy review and customer
reviews, has been run live with OpenRouter and Tavily. Exa and Context.dev are tested
offline only so far. Langfuse monitoring is not built yet.

![Dashboard overview with demo data](docs/images/overview.png)

*All screenshots use the built-in demo. Its brands, products and prices are fictional.*

## Screenshots

**Products:** compare up to five products side by side.

![Side-by-side product comparison](docs/images/products.png)

**Pricing:** list, store and sale prices are kept apart.

![Price chart by product](docs/images/pricing.png)

**Strategy:** recommendations are marked as AI opinion and link to their sources.

![Prioritized recommendations](docs/images/strategy.png)

## Set up (Windows PowerShell)

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```powershell
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and fill in `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (suggested:
`anthropic/claude-haiku-5.5`) and `TAVILY_API_KEY`.

## Check and test

```powershell
# Makes one tiny real OpenRouter call
.venv\Scripts\python.exe check_setup.py

# Offline tests: no keys needed, no credits used
.venv\Scripts\python.exe -m pytest
```

## Open the dashboard

```powershell
.venv\Scripts\streamlit.exe run app.py
```

It opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

- **Demo (fictional data)** in the "Report to view" list shows every feature for
  free. It is always marked with an orange DEMO badge.
- Saved reports from `reports/` are in the same list and are also free to open.
- **Run research** uses paid API credits. The page shows each real step as it
  runs. Stop takes effect when the current step ends.
- If parts of the page show "Failed to fetch", refresh the browser. Chrome
  can cancel page files if it has only just started or the network changes.

The dashboard has no login, so it only accepts connections from this computer.

## Run live research in the terminal

Uses paid API calls. With Tavily only and three competitors, expect 36 searches
(28 without customer reviews, using `--no-sentiment`),
plus up to 16 if information is missing. `MAX_SEARCH_CALLS` in `.env` is a hard
limit on searches. Discovery uses every configured provider; the other searches
use the first one that returns results.

```powershell
.venv\Scripts\python.exe run_research.py

# Any company; see all options with --help
.venv\Scripts\python.exe run_research.py --company "Garmin" --category "dash cameras" --competitors 2

# Choose the search providers, in order
.venv\Scripts\python.exe run_research.py --providers exa tavily
```

Reports are saved in `reports/` as Markdown and JSON.

To redo only the strategy of the newest saved report, without paying for searches:

```powershell
.venv\Scripts\python.exe recheck_strategy.py
```

## How it works

```mermaid
flowchart TD
    A[Plan the research] --> B[Discover and rank competitors]
    B --> C[Create one task per brand]
    C --> D1[Main brand:<br/>research and extract]
    C --> D2[Competitor 1:<br/>research and extract]
    C --> D3[More competitors:<br/>research and extract]
    D1 --> E[Validate the evidence]
    D2 --> E
    D3 --> E
    E -->|Important facts missing,<br/>at most 2 extra rounds| C
    E --> F[Read customer reviews]
    F --> G[Write the strategy and SWOT]
    G --> H[Review the strategy<br/>against the collected pages]
    H --> I[Cited report and quality scores]
```

The brands are researched at the same time. Extra rounds cover only the missing facts,
and reading customer reviews can be turned off.

Confidence is set by fixed rules, not by the LLM:

- **High:** supported by the manufacturer's site or by two independent sites
- **Medium:** supported by one other site, or there is an issue such as a price conflict
- **Low:** only partly supported, or not checked

**Customer reviews** are read by a separate agent, up to 30 per brand. For the United
States it skips most foreign sites, and it always skips known complaint-only sites.
Each opinion needs an exact quote, and code drops any quote that is not on its page.
Code also does the counting. The result is a small sample, not a survey, and the
strategy does not use it.

The **strategy review** looks for mistakes in the AI's advice. It searches every
collected page for text that could prove a point wrong, including products that
extraction missed:

- **Contradicted** points are removed and listed with the reason.
- **Weak** points stay, with a reviewer's note, and cannot be high priority.
- Model numbers and prices that are not in the checked facts are flagged.
- Points that rely on something **not being found** get a note, because that does not
  prove a product lacks it.

If planning or discovery fails, the workflow goes straight to a partial report.
Code checks the LLM's answers: competitors, model numbers and prices must appear
on the page they cite, or they are dropped.

## Quality scores

Every report is scored by code on competitor relevance, completeness, citation
coverage, evidence accuracy and strength, news freshness, strategy reliability and
workflow reliability. Run time, AI calls and the real OpenRouter cost are recorded
too. See the **Quality** tab, or compare saved reports for free:

```powershell
.venv\Scripts\python.exe evaluate_reports.py
```

A high score means the report follows its sources. It does not prove that the
sources are right or up to date.

## Research history

The **History** tab compares runs on the same company, category and market: size,
cost, quality scores and price changes. It uses `reports/history.sqlite3`, an index
built from the saved JSON reports. Deleting that file is safe: it is rebuilt.

## Project layout

| Path | Purpose |
| --- | --- |
| `models/schemas.py` | Shape and validation rules for all data |
| `workflows/state.py` | Shared state that agents read and write |
| `config/settings.py` | Loads `.env` and reports missing settings |
| `services/llm_service.py` | The only code that calls OpenRouter |
| `check_setup.py` | Setup and connection checker |
| `services/report_service.py` | Writes the Markdown and JSON reports |
| `agents/` | Orchestrator, discovery, research, extraction, validation, customer sentiment, strategy, strategy review |
| `tools/` | Common search interface; Tavily, Exa and Context.dev |
| `prompts/` | Instructions given to the LLM |
| `models/drafts.py` | Simple shapes the LLM fills in before checking |
| `workflows/research_graph.py` | Connects the agents with LangGraph |
| `app.py` | The dashboard page |
| `online_demo/` | Public demo page: sample data only, cannot run research |
| `dashboard/page.py` | Lays out one report; shared by the dashboard and the demo |
| `dashboard/data.py` | Turns a report into tables and price segments |
| `dashboard/sections.py` | Draws each tab |
| `dashboard/runner.py` | Runs live research in the background |
| `data/sample_research.json` | Fictional demo report |
| `.streamlit/config.toml` | Colors and local-only access |
| `run_research.py` | Terminal command for live research |
| `services/quality_service.py` | Calculates the quality scores |
| `services/history_service.py` | SQLite history of past runs |
| `services/sentiment_service.py` | Counts customer comments |
| `evaluate_reports.py` | Compares the scores of saved reports |
| `recheck_strategy.py` | Redoes the strategy of a saved report |
| `tests/` | Automated tests |

## Roadmap

1. **Foundation** (done)
2. **Terminal MVP** (done)
3. **Enhanced research** (done)
4. **Streamlit dashboard**, demo mode and downloads (done)
5. Strategy review, quality scores, SQLite history, customer sentiment (done); Langfuse

## Design rules

- Every extracted fact must list at least one source.
- Unverified values are stored as empty and shown as "Not available".
- Relevance scores are calculated estimates, not market share.
- AI recommendations are stored separately from verified findings.
