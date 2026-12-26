"""Offline tests: no language model, no server, no model download."""
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
sys.modules.pop("llm_settings", None)  # every bot has its own module of this name

import copilot
import floorplan_system
import vector_store


class FakeEmbeddings:
    dimension = 4

    def generate_plan_embedding(self, plan):
        return np.ones(4, dtype="float32")

    def generate_query_embedding(self, query):
        return np.ones(4, dtype="float32")


def test_rule_based_fallback_reads_rooms_and_area():
    extractor = copilot.ConstraintExtractor.__new__(copilot.ConstraintExtractor)
    found = extractor._fallback_extract("2 bedroom, 1 bath flat with kitchen, 1000 sq ft")
    counts = {room["type"]: room["count"] for room in found["rooms"]}
    assert counts == {"bedroom": 2, "bathroom": 1, "kitchen": 1}
    assert found["constraints"]["total_area"] == pytest.approx(92.9, abs=0.1)


def test_layout_and_room_removal():
    generator = copilot.FloorPlanGenerator.__new__(copilot.FloorPlanGenerator)
    layout = generator._generate_layout({"rooms": [{"type": "bedroom", "count": 2, "min_area": 10}]}, "modern")
    assert len(layout["rooms"]) == 2
    assert layout["total_area"] == pytest.approx(24)

    modifier = copilot.FloorPlanModifier.__new__(copilot.FloorPlanModifier)
    plan = modifier._apply_modification(layout, {"operation": "remove_room", "target": "room_001"})
    assert [room["id"] for room in plan["rooms"]] == ["room_002"]


def test_plans_and_search_survive_a_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vector_store, "EmbeddingGenerator", FakeEmbeddings)
    plan = {"id": "p1", "name": "Flat", "total_area": 50, "rooms": [{"type": "bedroom"}]}

    floorplan_system.FloorPlanSystem().store_floor_plan(plan, validate=False)
    restarted = floorplan_system.FloorPlanSystem()

    assert [p["name"] for p in restarted.list_floor_plans()] == ["Flat"]
    assert restarted.vector_search.search("flat", k=1)[0]["id"] == "p1"
