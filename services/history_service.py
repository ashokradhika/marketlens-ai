"""Research history in SQLite, to compare prices and scores between runs.

The JSON files in reports/ stay the originals. The database is only an index built
from them, so it can be deleted at any time and is rebuilt on the next visit.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from agents.common import squash
from agents.evidence_validator import seller_key
from models.schemas import FinalReport, PriceType, ResearchRequest
from services.quality_service import score_report

DATABASE_NAME = "history.sqlite3"
VERSION = 4  # raise this when the tables change: old databases are then rebuilt
TABLES = """
CREATE TABLE runs (
    file TEXT PRIMARY KEY,
    topic TEXT NOT NULL,          -- company, category and market: runs we may compare
    generated_at TEXT NOT NULL,
    competitors TEXT NOT NULL,
    products INTEGER NOT NULL,
    sources INTEGER NOT NULL,
    searches INTEGER,             -- empty for older reports
    cost_usd REAL
);
CREATE TABLE prices (
    file TEXT NOT NULL REFERENCES runs(file) ON DELETE CASCADE,
    product_key TEXT NOT NULL,
    product TEXT NOT NULL,
    price_type TEXT NOT NULL,
    seller_key TEXT NOT NULL,
    seller TEXT,
    currency TEXT NOT NULL,
    amount REAL NOT NULL,
    pages TEXT NOT NULL,          -- IDs of the pages that show this price
    url TEXT
);
CREATE TABLE scores (
    file TEXT NOT NULL REFERENCES runs(file) ON DELETE CASCADE,
    measure TEXT NOT NULL,
    score INTEGER
);
CREATE INDEX prices_by_file ON prices(file);
"""


@contextmanager
def _database(folder: Path) -> Iterator[sqlite3.Connection]:
    """Open, commit if all went well, and always close."""
    connection = sqlite3.connect(folder / DATABASE_NAME, timeout=10)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def topic(request: ResearchRequest) -> str:
    return "|".join(squash(t) for t in (request.company, request.category, request.geography))


def sync(folder: Path) -> list[str]:
    """Add new reports and forget deleted ones. Returns files that cannot be read."""
    files = {path.name: path for path in folder.glob("*.json")}
    if not files and not (folder / DATABASE_NAME).exists():
        return []
    unreadable = []
    with _database(folder) as db:
        db.execute("BEGIN IMMEDIATE")  # two open pages must not add the same report
        if db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
            for table in ("prices", "scores", "runs"):
                db.execute(f"DROP TABLE IF EXISTS {table}")
            for statement in TABLES.split(";"):
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {VERSION}")
        known = {row[0] for row in db.execute("SELECT file FROM runs")}
        db.executemany("DELETE FROM runs WHERE file = ?", [(f,) for f in known - files.keys()])
        for name in sorted(files.keys() - known):
            try:
                text = files[name].read_text(encoding="utf-8")
                report = FinalReport.model_validate_json(text)
            except (OSError, UnicodeDecodeError, ValidationError):
                unreadable.append(name)
                continue
            if report.mode == "live":
                _add(db, name, report)
    return unreadable


def _add(db: sqlite3.Connection, file: str, report: FinalReport) -> None:
    db.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            file,
            topic(report.request),
            report.generated_at.isoformat(),
            ", ".join(c.name for c in report.competitors),
            len(report.products),
            len(report.sources),
            sum(e.search_calls for e in report.events) if report.events else None,
            report.usage.cost_usd if report.usage else None,
        ),
    )
    db.executemany(
        "INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                file, p.key, p.label, price.price_type.value, seller_key(price, p.brand),
                price.retailer, price.currency, price.amount, " ".join(price.source_ids),
                next((report.sources[i].url for i in price.source_ids if i in report.sources), None),
            )
            for p in report.products
            for price in p.prices
        ],
    )  # fmt: skip
    db.executemany(
        "INSERT INTO scores VALUES (?, ?, ?)",
        [(file, metric.name, metric.score) for metric in score_report(report)],
    )


def _query(folder: Path, sql: str, request: ResearchRequest) -> pd.DataFrame:
    if not (folder / DATABASE_NAME).exists():
        return pd.DataFrame()
    with _database(folder) as db:
        return pd.read_sql_query(sql, db, params=(topic(request),))


def past_runs(folder: Path, request: ResearchRequest) -> pd.DataFrame:
    """One row per run on the same company, category and market, newest first."""
    runs = _query(folder, "SELECT * FROM runs WHERE topic = ?", request)
    if runs.empty:
        return runs
    scores = _query(
        folder,
        "SELECT file, measure, score FROM scores JOIN runs USING (file) WHERE topic = ?",
        request,
    )
    # float keeps "not measured" as an empty cell instead of a zero
    wide = scores.astype({"score": float}).pivot(index="file", columns="measure", values="score")
    runs["generated_at"] = pd.to_datetime(runs["generated_at"], format="ISO8601", utc=True)
    merged = runs.merge(wide.reset_index(), on="file", how="left")
    return merged.sort_values("generated_at", ascending=False).drop(columns="topic")


def price_history(folder: Path, request: ResearchRequest) -> pd.DataFrame:
    """The price per product, type, seller and run.

    If one run found several prices for the same seller, we cannot tell which one is
    right, so that run is left out for that product and seller.
    """
    prices = _query(
        folder,
        """
        SELECT generated_at, product_key, MAX(product) AS product, price_type, seller_key,
               MAX(seller) AS seller, currency, MIN(amount) AS amount,
               GROUP_CONCAT(pages, ' ') AS pages, MAX(url) AS url
        FROM prices JOIN runs USING (file)
        WHERE topic = ? AND seller_key <> ''
        GROUP BY file, product_key, price_type, seller_key, currency
        HAVING MAX(amount) - MIN(amount) < 0.01
        ORDER BY generated_at
        """,
        request,
    )
    if not prices.empty:
        prices["generated_at"] = pd.to_datetime(
            prices["generated_at"], format="ISO8601", utc=True
        )
    return prices


def price_changes(folder: Path, request: ResearchRequest) -> pd.DataFrame:
    """Compare the two most recent prices of the same product, seller and price type."""
    history = price_history(folder, request)
    if history.empty:
        return history
    rows = []
    for _, group in history.groupby(["product_key", "price_type", "seller_key", "currency"]):
        if len(group) < 2 or group["price_type"].iloc[0] == PriceType.REFERENCE:
            continue
        before, now = group.iloc[-2], group.iloc[-1]
        rows.append(
            {
                "Product": now["product"],
                "Seller": now["seller"],
                "Type": now["price_type"],
                "Currency": now["currency"],
                "Before": before["amount"],
                "Now": now["amount"],
                "Change": now["amount"] - before["amount"],
                "Change %": (now["amount"] - before["amount"]) / before["amount"] * 100,
                # From different pages, a difference may not be a real price change.
                "Same page": bool(set(before["pages"].split()) & set(now["pages"].split())),
                "Before date": before["generated_at"],
                "Now date": now["generated_at"],
                "Before page": before["url"],
                "Now page": now["url"],
            }
        )
    changes = pd.DataFrame(rows)
    if changes.empty:
        return changes
    return changes.sort_values(
        ["Same page", "Change %"], key=lambda column: column.abs(), ascending=False
    )
