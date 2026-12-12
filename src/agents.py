"""
Multi-Agent Definitions for BuildMind AI (Construction Intelligence Platform).

Architecture combines four Mission-7 patterns into a 2-level hierarchy:
1. Router Pattern: Triage Router classifies severity/phase & selects relevant Level-2 specialists.
2. Orchestrator-Workers (Send): Dispatches selected specialists in parallel with tailored briefs.
3. Specialized Level-2 Tool Agents: 4 distinct ReAct agents with isolated discipline tools.
4. Maker-Checker Reflection Loop: Synthesizer builds the plan; QA Auditor verifies against
   raw tool evidence and loops back for targeted revision if defects are found.
"""

from __future__ import annotations

from typing import Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel, Field

from src.config import get_groq_model
from src.knowledge_base import (
    COST_SCHEDULE_TOOLS,
    EHS_TOOLS,
    MEP_TOOLS,
    STRUCTURAL_TOOLS,
)

SpecialistKey = Literal[
    "structural_specialist",
    "mep_specialist",
    "cost_schedule_specialist",
    "ehs_safety_specialist",
]

SPECIALIST_META: dict[str, dict[str, str]] = {
    "structural_specialist": {
        "label": "Structural & Constructability Engineer",
        "short": "Structural",
        "icon": "🏗️",
        "focus": "Geotechnical stability, concrete curing maturity, PT tendons, steel deflection & code compliance",
    },
    "mep_specialist": {
        "label": "MEP & BIM Clash Coordinator",
        "short": "MEP & BIM",
        "icon": "⚡",
        "focus": "Chilled-water/HV clearances, hydraulic head loss, slab sleeve shifts & LOD 400 clashes",
    },
    "cost_schedule_specialist": {
        "label": "Cost, BOQ & Critical-Path Analyst",
        "short": "Cost & Schedule",
        "icon": "📊",
        "focus": "Direct rework, crew/crane standby burn, float consumption & Liquidated Damages exposure",
    },
    "ehs_safety_specialist": {
        "label": "EHS Safety & Regulatory Gatekeeper",
        "short": "EHS & Permits",
        "icon": "🦺",
        "focus": "OSHA/NFPA stop-work triggers, shoring, crane wind limits, hot-work & environmental permits",
    },
}


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------
class SpecialistTask(BaseModel):
    specialist: SpecialistKey = Field(
        description="Exact node key of the Level-2 specialist agent to dispatch"
    )
    focus_instruction: str = Field(
        description="Specific technical questions and parameters this specialist must investigate using its tools"
    )


class TriagePlan(BaseModel):
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = Field(
        description="Overall construction site risk severity"
    )
    project_phase: str = Field(
        description="Short label of construction phase, e.g. 'Substructure & PT Podium'"
    )
    routing_rationale: str = Field(
        description="1-2 sentences explaining why these specific specialists are required"
    )
    dispatches: list[SpecialistTask] = Field(
        description="List of 2 to 4 unique Level-2 specialist tasks to execute in parallel"
    )


class AuditVerdict(BaseModel):
    decision_status: Literal["GO", "CONDITIONAL HOLD", "STOP-WORK"] = Field(
        description="Overall site execution gate decision supported by the specialists"
    )
    risk_score: int = Field(
        ge=0,
        le=100,
        description="Overall project risk score from 0 (low) to 100 (extreme)",
    )
    estimated_cost_exposure_usd: int = Field(
        ge=0,
        description="Total estimated USD financial exposure grounded in the Cost Analyst output",
    )
    net_schedule_delay_days: float = Field(
        ge=0.0,
        description="Estimated net critical-path delay in calendar days grounded in the Cost/Schedule output",
    )
    checked_criteria: list[str] = Field(
        description="3-5 concrete audit checks verified against specialist tool evidence"
    )
    passed: bool = Field(
        description="True ONLY if the executive brief matches specialist tool numbers, includes all EHS stop-work/permit gates, and resolves cross-discipline clashes"
    )
    defects_found: str = Field(
        description="Specific contradictions or missing safety/cost/technical items, or 'None'"
    )
    revision_instruction: str = Field(
        description="Actionable fix instruction for the Synthesizer if passed=False, else 'None'"
    )


# ---------------------------------------------------------------------------
# Helper: Extract tool calls and outputs from LangChain agent message history
# ---------------------------------------------------------------------------
def extract_agent_trace(messages: list) -> tuple[str, list[dict[str, str]]]:
    """Return (final_text, list_of_tool_calls_with_outputs) from agent messages."""
    tool_outputs_by_id: dict[str, str] = {}
    tool_calls_ordered: list[dict[str, str]] = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_outputs_by_id[msg.tool_call_id] = str(msg.content)

    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tc_id = tc.get("id", "")
                tool_calls_ordered.append(
                    {
                        "tool": tc.get("name", "unknown_tool"),
                        "args": str(tc.get("args", {})),
                        "output": tool_outputs_by_id.get(tc_id, "(no output captured)"),
                    }
                )

    final_content = ""
    if messages:
        last = messages[-1]
        final_content = str(getattr(last, "content", "")).strip()
    return final_content, tool_calls_ordered


# ---------------------------------------------------------------------------
# Agent Builders (called dynamically with chosen reasoning_effort)
# ---------------------------------------------------------------------------
def build_triage_router(reasoning_effort: str = "low"):
    model = get_groq_model(temperature=0.0, max_tokens=450, reasoning_effort=reasoning_effort)
    return model.with_structured_output(TriagePlan)


def build_specialist_agents(reasoning_effort: str = "low") -> dict[str, object]:
    """Create the 4 specialized Level-2 ReAct tool-using agents."""
    # Compact max_tokens keeps per-call TPM reservations well within Groq's 8K TPM free tier
    eng_model = get_groq_model(temperature=0.0, max_tokens=300, reasoning_effort=reasoning_effort)
    cost_model = get_groq_model(temperature=0.0, max_tokens=300, reasoning_effort=reasoning_effort)
    ehs_model = get_groq_model(temperature=0.0, max_tokens=280, reasoning_effort=reasoning_effort)

    structural_agent = create_agent(
        model=eng_model,
        tools=STRUCTURAL_TOOLS,
        system_prompt=(
            "You are a Senior Structural & Geotechnical Engineer. "
            "Call your relevant tools ONCE in a single turn (`lookup_structural_codes` and `calculate_concrete_and_structural_margin` if concrete pour applies), "
            "then write a crisp 90-word assessment: (1) Verified Code Findings, (2) Hold Points, (3) Remedies."
        ),
    )

    mep_agent = create_agent(
        model=eng_model,
        tools=MEP_TOOLS,
        system_prompt=(
            "You are a Lead MEP & BIM Clash Coordinator. "
            "Call your relevant tools ONCE in a single turn (`lookup_mep_clearances` and `check_mep_clash_and_reroute` if shaft shift applies), "
            "then write a crisp 90-word assessment: (1) Clash Analysis, (2) Hydraulic/Clearance Impact, (3) Reroute Fix."
        ),
    )

    cost_agent = create_agent(
        model=cost_model,
        tools=COST_SCHEDULE_TOOLS,
        system_prompt=(
            "You are a Chief Quantity Surveyor & Schedule Analyst. "
            "Call `lookup_commercial_rates` and `calculate_cost_and_schedule_impact` ONCE in a single turn with realistic numbers, "
            "then write a crisp 90-word breakdown: (1) Direct/Standby Cost, (2) Critical-Path Slip & LD Exposure, (3) Recovery."
        ),
    )

    ehs_agent = create_agent(
        model=ehs_model,
        tools=EHS_TOOLS,
        system_prompt=(
            "You are a Construction EHS & Permit Director. "
            "Call `lookup_ehs_regulations` and `evaluate_stop_work_gate` ONCE in a single turn, "
            "then write a crisp 90-word verdict: (1) Regulatory Triggers, (2) Stop-Work Gate, (3) Mandatory Controls."
        ),
    )

    return {
        "structural_specialist": structural_agent,
        "mep_specialist": mep_agent,
        "cost_schedule_specialist": cost_agent,
        "ehs_safety_specialist": ehs_agent,
    }


def build_synthesizer(reasoning_effort: str = "low"):
    """Executive Synthesizer produces the unified multi-discipline construction command brief."""
    return get_groq_model(temperature=0.1, max_tokens=1100, reasoning_effort=reasoning_effort)


def build_qa_auditor(reasoning_effort: str = "low"):
    """QA Maker-Checker Auditor validates numbers, safety gates, and clash logic."""
    model = get_groq_model(temperature=0.0, max_tokens=500, reasoning_effort=reasoning_effort)
    return model.with_structured_output(AuditVerdict)
