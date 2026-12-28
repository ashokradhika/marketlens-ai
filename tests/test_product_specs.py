"""Finding pages that disagree about power and impedance. No keys, no credits."""

import pytest

from agents.evidence_validator import build_claims, build_findings
from dashboard import data
from models.schemas import Product
from services.product_specs import rms_watts, spec_conflicts
from services.report_service import to_markdown
from tests.fakes import page
from tests.test_dashboard import report_of


def subwoofer(audio, model="SUB-1234") -> Product:
    return Product(
        brand="Acme",
        name="Sub",
        model_number=model,
        audio_specifications=audio,
        source_ids=["S1"],
    )


def conflicts(audio, *texts, model="SUB-1234", url="https://shop{}.example/x"):
    pages = [page(url.format(n), text) for n, text in enumerate(texts)]
    return spec_conflicts(subwoofer(audio, model), {p.source_id: p for p in pages})


def test_two_shops_that_disagree_are_flagged():
    """A live report showed "Dual 4 ohm" although another shop said single."""
    found = conflicts(
        "500 W RMS, dual 4-ohm voice coils",
        'SUB-1234 12" Subwoofer * 500 Watts RMS * Dual 4-Ohm Voice Coils',
        'SUB-1234 12" Car Subwoofer 500W RMS 4 Ohm Single Voice Coil NEW',
        "SUB-1234 300W RMS",
    )
    assert found == {
        "Power": "shown as 500 W RMS, but shop2.example says 300 W RMS",
        "Impedance": "shown as Dual 4 ohm, but shop1.example says Single 4 ohm",
    }


@pytest.mark.parametrize(
    "text",
    [
        "SUB-1234 $99 Quick Shop Power Single 2-Ohm Subwoofer SUB-9999",  # next product
        "SUB-1234 ## Punch 2-Ohm DVC Subwoofer",
        "SUB-1234 SUB-1299 single 2 ohm 100 W RMS",
        "SUB-1234P single 2 ohm 100 W RMS",  # a different, longer model number
        "SUB-1234 wired to 2 ohm",  # two 4 ohm coils can be wired like this
        "SUB-1234 1200 W peak",  # peak power is not RMS
        "SUB-1234 Peak Power Handling 1200 watts RMS Power Handling 500 watts",
        "SUB-1234 Peak Power Handling 1200 watts RMS Power Hand",  # cut off
    ],
)
def test_text_that_does_not_disagree_is_not_flagged(text):
    assert conflicts("500 W RMS, dual 4-ohm voice coils", text) == {}


def test_forum_chat_is_ignored():
    text = "SUB-1234 I had two strapped at single 1 ohm 100 W RMS"
    assert conflicts("500 W RMS, dual 4 ohm", text, url="https://x{}.example/forum/1") == {}


def test_rms_in_a_specification_list():
    text = "Peak Power Handling 1200 watts RMS Power Handling 350 watts"
    assert rms_watts(subwoofer(text)) == 350


def test_conflict_reaches_the_table_the_download_and_the_confidence():
    item = subwoofer("500 W RMS, dual 4-ohm voice coils")
    shop = page("https://shop.example/x", "SUB-1234 500W RMS 4 Ohm Single Voice Coil")
    sources = {shop.source_id: shop}
    report = report_of(item).model_copy(update={"sources": sources})
    assert "shop.example says Single 4 ohm" in data.product_table(report)["Conflicts"][0]
    assert "Sources disagree" in to_markdown(report)

    findings, _ = build_findings(build_claims([], [item], [], "US"), {}, [item], sources)
    [audio] = [f for f in findings if "audio" in f.claim]
    assert any("Sources disagree" in issue for issue in audio.issues)
