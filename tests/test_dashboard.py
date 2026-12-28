"""Dashboard tests. They use the demo data or fakes: no keys, no credits."""

import time

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from config.settings import ConfigurationError, load_settings
from dashboard import data, runner
from models.schemas import FinalReport, PricePoint, Product, ResearchRequest
from services import report_service
from services.report_service import to_markdown
from tests.fakes import FakeProvider
from tests.test_workflow import fake_llm, respond
from tools.search_provider import SearchService

KEYS = {"OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "some/model", "TAVILY_API_KEY": "k"}
DEMO = data.load_report(data.DEMO_FILE)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Fake keys and services, and a temporary reports folder."""
    for name in ("EXA_API_KEY", "CONTEXT_DEV_API_KEY"):
        monkeypatch.setenv(name, "")
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(report_service, "REPORTS_DIR", tmp_path)
    use_search(monkeypatch, respond)
    monkeypatch.setattr(runner, "create_llm", lambda *args: fake_llm())
    monkeypatch.setattr(runner, "check_model_supports_structured_output", lambda model: None)
    st.cache_resource.clear()
    yield tmp_path
    st.cache_resource.clear()


def use_search(monkeypatch, answer):
    service = SearchService([FakeProvider(answer)], 50)
    monkeypatch.setattr(runner, "create_search_service", lambda settings, providers: service)


def app() -> AppTest:
    return AppTest.from_file("../app.py", default_timeout=30).run()


def start_run() -> runner.ResearchRun:
    run = runner.ResearchRun(
        ResearchRequest(company="Acme"), load_settings(KEYS), "some/model", ["tavily"]
    )
    run.start()
    return run


def product(model, brand="Acme", **extra) -> Product:
    return Product(brand=brand, name="R", model_number=model, source_ids=["S1"], **extra)


def price(amount, kind="retail", currency="USD") -> PricePoint:
    return PricePoint(amount=amount, price_type=kind, currency=currency, source_ids=["S1"])


def report_of(*products) -> FinalReport:
    return FinalReport(
        research_id="x", mode="live", request=ResearchRequest(company="Acme"), products=products
    )


# --- Demo data ---


def test_demo_is_marked_and_uses_only_reserved_links():
    assert DEMO.mode == "demo"
    assert all(data.site(s).endswith(".example") for s in DEMO.sources.values())
    assert "DEMO DATA" in to_markdown(DEMO)


def test_demo_citations_all_exist():
    items = [*DEMO.products, *DEMO.findings, *DEMO.developments, *DEMO.competitors]
    assert all(i in DEMO.sources for item in items for i in item.source_ids)


# --- Tables ---


def test_web_text_cannot_add_images_or_links():
    assert "![" not in data.safe("![x](https://tracker.example/a.png)")


def test_currencies_are_never_mixed():
    report = report_of(
        product("A", prices=[price(100), price(90, currency="CAD")]), product("B", prices=[price(5)])
    )
    assert list(data.price_table(report)["Price"]) == [100, 5]
    assert data.other_currency_count(report) == 1


def test_crossed_out_price_is_not_a_store_price():
    item = product("A", prices=[price(300, "reference"), price(200, "sale")])
    assert data.store_price(item, "USD") == 200
    assert data.store_price(product("B", prices=[price(300, "reference")]), "USD") is None


def test_segments_and_difference_from_main_brand():
    report = report_of(
        product("A", prices=[price(100)]),
        product("B", brand="Bolt", prices=[price(110)]),
        product("C", prices=[price(500)]),
        product("D", brand="Bolt", prices=[price(520)]),
        product("E", prices=[price(900)]),
        product("F", brand="Bolt", prices=[price(1000)]),
    )
    names, _ = data.segments(report)
    assert names["acme|a"] == "Entry-level" and names["bolt|f"] == "Premium"
    table = data.segment_table(report)
    row = table[(table["Segment"] == "Premium") & (table["Brand"] == "Bolt")].iloc[0]
    assert row["Versus main brand"] == 100


def test_unknown_feature_is_not_reported_as_missing():
    report = report_of(product("A"), product("B", apple_carplay="wired", bluetooth="no"))
    cells = data.feature_matrix(report).set_index("Feature")["Acme"]
    assert cells["Apple CarPlay"] == "✓ 1 of 2 (1 unknown)"
    assert cells["Wireless Apple CarPlay"] == "? None confirmed (1 unknown)"
    assert cells["Bluetooth"] == "? None confirmed (1 unknown)"


def test_damaged_report_is_not_a_crash(tmp_path):
    (tmp_path / "bad.json").write_text("{")
    assert data.load_report(tmp_path / "bad.json") is None


# --- Live runner ---


def test_run_records_real_steps_and_saves_the_report(offline):
    run = start_run()
    run.wait(20)
    assert run.error is None and run.saved_as.parent == offline
    names = [s.name for s in run.steps.values()]
    assert names[0] == "Plan the research" and names[-1] == "Compile the report"
    assert {s.brand for s in run.steps.values() if s.brand} == {"Acme", "Bolt"}
    assert all(s.seconds is not None for s in run.steps.values())
    assert data.load_report(run.saved_as).events


def test_setup_problem_is_shown_not_hidden(monkeypatch):
    def fail(model):
        raise ConfigurationError("Model not found")

    monkeypatch.setattr(runner, "check_model_supports_structured_output", fail)
    run = start_run()
    run.wait(20)
    assert run.error == "Model not found" and run.report is None


def test_stop_ends_early_and_only_one_run_at_a_time(monkeypatch, offline):
    def slow(query):
        time.sleep(0.5)
        return respond(query)

    use_search(monkeypatch, slow)
    manager = runner.RunManager()
    make = lambda: runner.ResearchRun(  # noqa: E731
        ResearchRequest(company="Acme"), load_settings(KEYS), "m", ["tavily"]
    )
    first = make()
    assert manager.start(first) and not manager.start(make())
    first.request_stop()
    first.wait(20)
    assert first.stopped and first.report is None and not list(offline.iterdir())


# --- The page ---


def test_page_opens_with_demo_and_says_so():
    page = app()
    assert not page.exception
    assert page.title[0].value == "Lumora Audio"
    assert "Demo data" in page.warning[0].value
    assert page.metric[1].value == str(len(DEMO.products))


def test_missing_key_is_explained_and_blocks_the_run(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", " ")
    page = app()
    assert not page.exception
    assert any("OPENROUTER" in e.value.replace("\\", "") for e in page.error)
    assert page.sidebar.button[0].disabled


def test_run_button_researches_and_shows_the_new_report():
    page = app()
    page.sidebar.text_input[0].set_value("Acme")
    page.sidebar.button[0].click().run()
    for _ in range(50):
        if page.title[0].value == "Acme":
            break
        time.sleep(0.2)
        page.run()
    assert not page.exception
    assert page.title[0].value == "Acme"
    assert not any("Demo data" in w.value for w in page.warning)


def test_comparison_grid_has_products_across_and_features_down():
    report = report_of(
        product("A", prices=[price(300)], screen_size_inches=7, apple_carplay="wired"),
        product("B", brand="Bolt", prices=[price(900)]),
        product("C", brand="Bolt", prices=[price(320)]),
    )
    keys = data.default_comparison(report)
    assert keys == ["acme|a", "bolt|c"]  # Bolt's closest price, not its first product
    grid = data.comparison_grid(report, keys).set_index("Feature")
    assert list(grid.columns) == ["Acme A", "Bolt C"]
    assert grid.loc["Screen"].tolist() == ["7 inches", "Not available"]
    assert "Warranty" not in grid.index  # nobody has it, so the row is left out


def test_online_demo_shows_only_the_sample_and_cannot_run_research(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "secret-test-key")
    page = AppTest.from_file("../online_demo/demo_app.py", default_timeout=30).run()
    assert not page.exception
    assert DEMO.request.company in [title.value for title in page.title]
    assert "fictional" in page.warning[0].value
    assert not page.text_input and not page.sidebar.button and not page.sidebar.selectbox
    assert "secret-test-key" not in str(page)


def test_subwoofer_size_is_not_shown_as_a_screen():
    def subwoofer(model, name, **extra):
        return Product(brand="Acme", name=name, model_number=model, source_ids=["S1"], **extra)

    report = report_of(
        subwoofer("W1", "W1 PRO Series 12-inch Subwoofer"),
        subwoofer("W2", 'Power 13.5" Subwoofer', screen_size_inches=13),  # wrong field
        subwoofer("W3", "6x9-inch speaker"),
    )
    table = data.product_table(report)
    assert "Screen" not in table
    assert table["Size"].tolist()[:2] == [12, 13.5] and table["Size"].isna()[2]
    assert "Screen of 9 inches or more" not in str(data.feature_matrix(report))
    assert "| Size | Power (RMS) | Impedance |" in to_markdown(report) and "| Screen |" not in to_markdown(report)


def test_receivers_never_take_the_screen_size_from_the_name():
    report = report_of(product("A", apple_carplay="wired").model_copy(update={"name": "7-inch kit"}))
    assert data.product_table(report)["Screen"].isna().all()


@pytest.mark.parametrize(
    ("name", "audio", "watts", "ohms"),
    [
        ("Sub", "1100 W max power, 250 W RMS, single 4-ohm voice coil", 250, "Single 4 ohm"),
        ("Sub", "RMS 50-100W, peak 200W, single 4 ohm voice coil", 100, "Single 4 ohm"),
        ("Sub", "100-350 watts RMS (175 watts per coil); 700 watts peak", 350, None),
        ("Sub", "3500 W max power, 1800 W nominal", 1800, None),
        ("Sub", "1300 W, built-in 350 W Class-D amplifier", None, None),
        ("Sub", "1,200 Watts RMS", 1200, None),
        ('Punch 15" 4-Ohm DVC Subwoofer', None, None, "Dual 4 ohm"),
        ("Sub", "Impedance 4 DVC ohm; Re 0.9 Ω", None, "Dual 4 ohm"),
        ('10" 1Ω SVC Sub', "dual wound single 2.5 in copper voice coil", None, "Single 1 ohm"),
        ("CompQ 15 inch 2 Ohm Subwoofer", None, None, "2 ohm"),
        ("Sub", "dual 1.5-ohm voice coils", None, "Dual 1.5 ohm"),
    ],
)
def test_power_and_impedance_are_read_from_the_text(name, audio, watts, ohms):
    item = Product(brand="Acme", name=name, audio_specifications=audio, source_ids=["S1"])
    row = data.product_table(report_of(item)).iloc[0]
    assert (row["Power"], row["Impedance"]) == (watts, ohms)
