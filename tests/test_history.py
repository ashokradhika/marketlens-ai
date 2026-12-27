"""Research history: built from report files, in a temporary folder."""

from datetime import UTC, datetime

import pytest
from streamlit.testing.v1 import AppTest

from models.schemas import ResearchRequest
from services import history_service as history
from services import report_service
from services.report_service import save_report
from tests.test_dashboard import DEMO, price, product, report_of

ACME = ResearchRequest(company="Acme")


def save(folder, day, *amounts, seller="Shop", **changes):
    prices = [price(a).model_copy(update={"retailer": seller}) for a in amounts]
    when = datetime(2026, 12, day, tzinfo=UTC)
    report = report_of(product("X-100", prices=prices))
    report = report.model_copy(update={"generated_at": when, "research_id": f"r{day}"} | changes)
    return save_report(report, folder)[1]


def test_price_change_between_runs(tmp_path):
    save(tmp_path, 1, 400)
    save(tmp_path, 2, 300, seller="SHOP")
    assert history.sync(tmp_path) == []
    [row] = history.price_changes(tmp_path, ACME).to_dict("records")
    assert (row["Before"], row["Now"], row["Change %"]) == (400, 300, -25)
    assert row["Same page"]


def test_syncing_twice_adds_nothing_twice(tmp_path):
    save(tmp_path, 1, 400)
    history.sync(tmp_path)
    history.sync(tmp_path)
    assert len(history.past_runs(tmp_path, ACME)) == 1
    assert len(history.price_history(tmp_path, ACME)) == 1


def test_deleted_report_leaves_the_history(tmp_path):
    path = save(tmp_path, 1, 400)
    save(tmp_path, 2, 300)
    history.sync(tmp_path)
    path.unlink()
    history.sync(tmp_path)
    assert list(history.price_history(tmp_path, ACME)["amount"]) == [300]


def test_unclear_prices_and_other_topics_are_not_compared(tmp_path):
    save(tmp_path, 1, 400)
    save(tmp_path, 2, 300, 350)  # the same shop shows two prices
    save(tmp_path, 3, 200, request=ResearchRequest(company="Acme", geography="Canada"))
    history.sync(tmp_path)
    assert history.price_changes(tmp_path, ACME).empty
    assert len(history.past_runs(tmp_path, ACME)) == 2


def test_damaged_and_demo_reports_are_skipped(tmp_path):
    (tmp_path / "bad.json").write_text("{")
    save_report(DEMO, tmp_path)
    assert history.sync(tmp_path) == ["bad.json"]
    assert history.past_runs(tmp_path, DEMO.request).empty


def test_old_database_is_rebuilt(tmp_path, monkeypatch):
    save(tmp_path, 1, 400)
    history.sync(tmp_path)
    monkeypatch.setattr(history, "VERSION", 99)
    history.sync(tmp_path)
    assert len(history.past_runs(tmp_path, ACME)) == 1


@pytest.mark.parametrize("runs", [0, 2])
def test_history_tab(tmp_path, monkeypatch, runs):
    for day in range(1, runs + 1):
        save(tmp_path, day, 100 * day)
    monkeypatch.setattr(report_service, "REPORTS_DIR", tmp_path)
    page = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not page.exception
    expected = "1 of 1 repeated prices are different." if runs else "The demo has no history"
    shown = [m.value for m in page.markdown] + [i.value for i in page.info]
    assert any(expected in text for text in shown)


def test_brand_shop_is_one_seller_however_it_is_spelled(tmp_path):
    save(tmp_path, 1, 400, seller="Acme")
    save(tmp_path, 2, 300, seller="Acme (manufacturer site)")
    history.sync(tmp_path)
    assert len(history.price_changes(tmp_path, ACME)) == 1


def test_prices_from_different_pages_are_marked(tmp_path):
    save(tmp_path, 1, 400)
    other = price(300).model_copy(update={"retailer": "Shop", "source_ids": ["S2"]})
    save(tmp_path, 2, products=[product("X-100", prices=[other])])
    history.sync(tmp_path)
    [row] = history.price_changes(tmp_path, ACME).to_dict("records")
    assert row["Change"] == -100 and not row["Same page"]
