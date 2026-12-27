"""Runs a tiny real LangGraph graph to prove parallel updates are not lost."""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from models.schemas import AgentEvent, Product, ResearchRequest, Source
from workflows.state import ResearchState, new_state


def fake_worker(task: dict) -> dict:
    brand = task["brand"]
    shared = Source(
        title="Shared", url="https://example.com/shared", provider="tavily", excerpt=brand
    )
    product = Product(brand=brand, name="Unit", model_number="M1", source_ids=[shared.source_id])
    return {
        "sources": {shared.source_id: shared},
        "products": {product.key: product},
        "events": [AgentEvent(agent="worker", status="completed", brand=brand)],
    }


def test_parallel_workers_merge_into_shared_state():
    brands = ["A", "BB", "CCC", "DDDD"]
    builder = StateGraph(ResearchState)
    builder.add_node("worker", fake_worker)
    builder.add_conditional_edges(
        START, lambda state: [Send("worker", {"brand": b}) for b in brands], ["worker"]
    )
    builder.add_edge("worker", END)

    result = builder.compile().invoke(new_state(ResearchRequest()))

    assert {p.brand for p in result["products"].values()} == set(brands)
    assert len(result["events"]) == 4
    # All four found the same page: stored once, with the text from each of them.
    [source] = result["sources"].values()
    assert all(brand in source.excerpt for brand in brands)
