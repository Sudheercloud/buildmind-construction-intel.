"""Unit and integration verification tests for BuildMind AI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_base import (
    calculate_concrete_and_structural_margin,
    calculate_cost_and_schedule_impact,
    check_mep_clash_and_reroute,
    evaluate_stop_work_gate,
    lookup_ehs_regulations,
    lookup_mep_clearances,
    lookup_structural_codes,
)
from src.graph import build_construction_graph, compute_parallel_metrics


def test_deterministic_tools():
    struct_msg = lookup_structural_codes.invoke({"topic": "groundwater"})
    assert "IS 9759" in struct_msg

    concrete_msg = calculate_concrete_and_structural_margin.invoke(
        {
            "volume_m3": 320.0,
            "grade": "M45",
            "temp_c": 35.0,
            "days_elapsed": 4.0,
        }
    )
    assert "Estimated Strength:" in concrete_msg
    assert "HIGH" in concrete_msg

    mep_msg = lookup_mep_clearances.invoke({"system_type": "chilled_water"})
    assert "ASHRAE" in mep_msg

    reroute_msg = check_mep_clash_and_reroute.invoke(
        {"shift_m": 1.35, "diameter_mm": 300, "system": "CHW Riser"}
    )
    assert "CRITICAL CLASH RISK" in reroute_msg

    cost_msg = calculate_cost_and_schedule_impact.invoke(
        {
            "rework_usd": 35000.0,
            "standby_days": 4.0,
            "crew_count": 30,
            "daily_ld_usd": 25000.0,
            "float_days": 2.0,
        }
    )
    # 4 standby days * (30*300 + 6000) = 60,000; 2 critical slip days * 25,000 = 50,000; total = 145,000
    assert "$145,000" in cost_msg

    ehs_msg = lookup_ehs_regulations.invoke({"hazard_topic": "excavation"})
    assert "OSHA 1926" in ehs_msg

    gate_msg = evaluate_stop_work_gate.invoke(
        {
            "severity": "CRITICAL",
            "permit_active": False,
            "shoring_verified": False,
            "wind_kmh": 15.0,
        }
    )
    assert "MANDATORY STOP-WORK" in gate_msg


def test_parallel_metrics():
    reports = [
        {"duration_sec": 4.0},
        {"duration_sec": 5.0},
        {"duration_sec": 3.0},
        {"duration_sec": 6.0},
    ]
    m = compute_parallel_metrics(reports, total_wall_sec=11.0)
    assert m["sequential_sum_sec"] == 18.0
    assert m["parallel_wall_sec"] == 6.0
    assert m["time_saved_sec"] == 12.0
    assert m["speedup_factor"] == 3.0


def test_graph_compiles():
    if not os.getenv("GROQ_API_KEY"):
        # Provide dummy key solely to verify LangGraph topology compilation offline
        os.environ["GROQ_API_KEY"] = "gsk_dummy_for_compile_test"
    graph = build_construction_graph(reasoning_effort="low", max_revisions=1)
    nodes = set(graph.get_graph().nodes.keys())
    expected = {
        "triage_router",
        "structural_specialist",
        "mep_specialist",
        "cost_schedule_specialist",
        "ehs_safety_specialist",
        "synthesizer",
        "qa_auditor",
    }
    assert expected.issubset(nodes)


if __name__ == "__main__":
    test_deterministic_tools()
    test_parallel_metrics()
    test_graph_compiles()
    print("All unit & topology tests passed!")
