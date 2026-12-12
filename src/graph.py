"""
LangGraph Multi-Agent Workflow for BuildMind AI.

Topology:
    START
      -> triage_router (Router Pattern: severity + dynamic specialist selection)
      -> [structural_specialist | mep_specialist | cost_schedule_specialist | ehs_safety_specialist]
         (Orchestrator-Workers via LangGraph `Send` -> executes selected Level-2 Tool Agents in PARALLEL)
      -> synthesizer (Merges specialist evidence into Executive Action Plan)
      -> qa_auditor (Maker-Checker Auditor verifies against raw tool outputs & safety gates)
      -> (FAIL & revisions < max_revisions -> synthesizer) | (PASS or max_revisions -> END)
"""

from __future__ import annotations

import operator
import random
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


def _invoke_with_backoff(runnable, payload, max_attempts: int = 6):
    """Invoke a LangChain/LangGraph runnable with smart backoff on Groq 429 or transient tool_use_failed."""
    for attempt in range(max_attempts):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "rate_limit" in msg.lower() or "RateLimitError" in type(exc).__name__
            is_tool_glitch = "tool_use_failed" in msg or "Tool call validation failed" in msg
            if (not is_rate_limit and not is_tool_glitch) or attempt == max_attempts - 1:
                raise
            if is_tool_glitch:
                time.sleep(0.5)
                continue
            match = re.search(r"try again in ([0-9.]+)s", msg, flags=re.IGNORECASE)
            wait_sec = float(match.group(1)) + random.uniform(0.5, 1.8) if match else (2.5 * (attempt + 1))
            time.sleep(min(wait_sec, 18.0))

from src.agents import (
    SPECIALIST_META,
    build_qa_auditor,
    build_specialist_agents,
    build_synthesizer,
    build_triage_router,
    extract_agent_trace,
)


class ConstructionState(TypedDict):
    project_name: str
    project_phase_hint: str
    budget_and_ld: str
    scenario_brief: str
    # Triage outputs
    severity: str
    detected_phase: str
    routing_rationale: str
    dispatches: list[dict]
    # Parallel specialist outputs (merged via operator.add)
    specialist_reports: Annotated[list[dict], operator.add]
    # Synthesis & Maker-Checker Reflection Loop
    executive_brief: str
    revisions: int
    audit_history: Annotated[list[dict], operator.add]
    latest_audit: dict
    # Observability trace
    trace: Annotated[list[str], operator.add]


class SpecialistPayload(TypedDict):
    project_name: str
    budget_and_ld: str
    scenario_brief: str
    focus_instruction: str


def build_construction_graph(
    reasoning_effort: str = "low",
    max_revisions: int = 2,
):
    """Compile the 2-level Construction Intelligence LangGraph workflow."""
    router_model = build_triage_router(reasoning_effort=reasoning_effort)
    specialists = build_specialist_agents(reasoning_effort=reasoning_effort)
    synthesizer_model = build_synthesizer(reasoning_effort=reasoning_effort)
    auditor_model = build_qa_auditor(reasoning_effort=reasoning_effort)

    # ------------------------------------------------------------------
    # Node 1: Triage Router
    # ------------------------------------------------------------------
    def triage_router(state: ConstructionState):
        t0 = time.perf_counter()
        prompt = (
            "You are the Chief Construction Intelligence Triage Router.\n"
            "Analyze this site situation / RFI / change-order brief and decide which Level-2 "
            "specialists must investigate in parallel.\n\n"
            "Available specialists:\n"
            "- structural_specialist: geotechnical stability, concrete curing, PT tendons, steel welds, crane anchors\n"
            "- mep_specialist: chilled-water/HVAC/electrical/fire risers, BIM clashes, hydraulic head loss\n"
            "- cost_schedule_specialist: rework cost, standby crew/crane burn, critical-path float, LD exposure\n"
            "- ehs_safety_specialist: OSHA stop-work triggers, shoring, crane wind cutoff, hot-work & environmental permits\n\n"
            "Select 2 to 4 unique specialists (include every discipline affected; for complex multi-discipline "
            "site risks, dispatch all 4). Give each selected specialist a sharp, parameter-rich investigation instruction.\n\n"
            f"Project: {state['project_name']}\n"
            f"Phase Hint: {state['project_phase_hint']}\n"
            f"Commercial Context: {state['budget_and_ld']}\n"
            f"Site Brief:\n{state['scenario_brief']}"
        )
        plan = _invoke_with_backoff(router_model, prompt)

        # Deduplicate specialist keys while preserving order
        seen: set[str] = set()
        clean_dispatches: list[dict] = []
        for item in plan.dispatches:
            if item.specialist not in seen:
                seen.add(item.specialist)
                clean_dispatches.append(item.model_dump())

        if not clean_dispatches:
            # Safe fallback: dispatch all four
            clean_dispatches = [
                {"specialist": key, "focus_instruction": "Analyze all discipline risks in the brief."}
                for key in SPECIALIST_META
            ]

        elapsed = round(time.perf_counter() - t0, 2)
        dispatched_names = ", ".join(SPECIALIST_META[d["specialist"]]["short"] for d in clean_dispatches)
        return {
            "severity": plan.severity,
            "detected_phase": plan.project_phase,
            "routing_rationale": plan.routing_rationale,
            "dispatches": clean_dispatches,
            "trace": [
                f"[Router · {elapsed}s] Severity={plan.severity} | Phase={plan.project_phase} | "
                f"Dispatched {len(clean_dispatches)} specialists in parallel: {dispatched_names}"
            ],
        }

    # ------------------------------------------------------------------
    # Conditional Fan-Out: Dispatch Level-2 Specialists in Parallel
    # ------------------------------------------------------------------
    def dispatch_specialists(state: ConstructionState):
        sends = []
        for item in state["dispatches"]:
            sends.append(
                Send(
                    item["specialist"],
                    {
                        "project_name": state["project_name"],
                        "budget_and_ld": state["budget_and_ld"],
                        "scenario_brief": state["scenario_brief"],
                        "focus_instruction": item["focus_instruction"],
                    },
                )
            )
        return sends

    # ------------------------------------------------------------------
    # Node Factory for Level-2 Specialized Tool Agents
    # ------------------------------------------------------------------
    def make_specialist_node(specialist_key: str):
        agent = specialists[specialist_key]
        meta = SPECIALIST_META[specialist_key]

        def specialist_node(payload: SpecialistPayload):
            t0 = time.perf_counter()
            user_msg = (
                f"PROJECT: {payload['project_name']}\n"
                f"COMMERCIAL CONTEXT: {payload['budget_and_ld']}\n"
                f"SITE SITUATION BRIEF:\n{payload['scenario_brief']}\n\n"
                f"ROUTER FOCUS INSTRUCTION:\n{payload['focus_instruction']}\n\n"
                "Run your domain tools first, cite exact tool outputs/standards, and keep your "
                "final answer structured and concise (under 240 words)."
            )
            result = _invoke_with_backoff(agent, {"messages": [HumanMessage(content=user_msg)]})
            final_text, tool_calls = extract_agent_trace(result.get("messages", []))
            elapsed = round(time.perf_counter() - t0, 2)

            report = {
                "key": specialist_key,
                "label": meta["label"],
                "short": meta["short"],
                "icon": meta["icon"],
                "focus_instruction": payload["focus_instruction"],
                "duration_sec": elapsed,
                "tool_calls": tool_calls,
                "analysis": final_text,
            }
            return {
                "specialist_reports": [report],
                "trace": [
                    f"[{meta['short']} Specialist · {elapsed}s] Completed with {len(tool_calls)} tool call(s)"
                ],
            }

        return specialist_node

    # ------------------------------------------------------------------
    # Node 3: Executive Synthesizer
    # ------------------------------------------------------------------
    def synthesizer(state: ConstructionState):
        t0 = time.perf_counter()
        specialist_blocks = []
        for rep in state["specialist_reports"]:
            tools_summary = "\n".join(
                f"  - Tool `{tc['tool']}`({tc['args']}) -> {tc['output']}"
                for tc in rep["tool_calls"]
            ) or "  - (no tools called)"
            specialist_blocks.append(
                f"### {rep['icon']} {rep['label']}\n"
                f"Tool Evidence:\n{tools_summary}\n\n"
                f"Specialist Assessment:\n{rep['analysis']}"
            )
        compiled_evidence = "\n\n---\n\n".join(specialist_blocks)

        if state["revisions"] == 0:
            prompt = (
                "You are the Project Director & Executive Construction Synthesizer.\n"
                "Synthesize all parallel specialist reports and tool outputs below into an actionable, "
                "executive-grade Construction Intelligence Command Brief.\n\n"
                "Required Markdown Sections (use exact headings):\n"
                "## 1. Executive Gate Decision & Headline\n"
                "State GO, CONDITIONAL HOLD, or STOP-WORK clearly, plus the core rationale.\n"
                "## 2. Cross-Discipline Clash & Dependency Matrix\n"
                "Markdown table linking Structural, MEP, EHS, and Critical-Path impacts.\n"
                "## 3. Financial & Critical-Path Exposure Summary\n"
                "Use ONLY the exact dollar and day figures computed by the Cost & Schedule Analyst's tools.\n"
                "## 4. Prioritized 48-Hour Recovery Sequence\n"
                "Numbered, dependency-ordered actions (EHS/permits first, engineering checks, then field execution).\n"
                "## 5. Draft Site Directive / RFI Notice\n"
                "A concise, formal memo ready to issue to contractors/SEOR.\n\n"
                f"Project: {state['project_name']}\n"
                f"Commercial Context: {state['budget_and_ld']}\n"
                f"Original Brief: {state['scenario_brief']}\n\n"
                f"SPECIALIST EVIDENCE:\n{compiled_evidence}"
            )
        else:
            last_audit = state.get("latest_audit", {})
            prompt = (
                "You are revising the Construction Intelligence Command Brief after a QA Maker-Checker audit.\n"
                f"QA Defects Found: {last_audit.get('defects_found', 'See notes')}\n"
                f"Mandatory Revision Instruction: {last_audit.get('revision_instruction', 'Fix all discrepancies')}\n\n"
                "Fix EVERY defect cited by the QA Auditor while preserving exact tool-grounded numbers, "
                "EHS stop-work/permit gates, and all 5 required Markdown sections.\n\n"
                f"SPECIALIST EVIDENCE:\n{compiled_evidence}\n\n"
                f"PREVIOUS DRAFT:\n{state['executive_brief']}"
            )

        reply = _invoke_with_backoff(synthesizer_model, prompt)
        elapsed = round(time.perf_counter() - t0, 2)
        version_num = state["revisions"] + 1
        return {
            "executive_brief": str(reply.content).strip(),
            "trace": [f"[Executive Synthesizer · {elapsed}s] Built Command Brief v{version_num}"],
        }

    # ------------------------------------------------------------------
    # Node 4: QA Maker-Checker Auditor
    # ------------------------------------------------------------------
    def qa_auditor(state: ConstructionState):
        t0 = time.perf_counter()
        raw_evidence = "\n\n".join(
            f"[{rep['label']}]\n"
            + "\n".join(f"Tool {tc['tool']}: {tc['output']}" for tc in rep["tool_calls"])
            + f"\nSummary: {rep['analysis']}"
            for rep in state["specialist_reports"]
        )
        prompt = (
            "You are the Chief QA & Commercial Maker-Checker Auditor.\n"
            "Verify the Executive Command Brief strictly against the raw Specialist Tool Evidence:\n"
            "1. Does the brief accurately reflect all EHS stop-work / permit / shoring / wind gates?\n"
            "2. Do the USD cost exposure and critical-path delay days match the Cost Analyst's tool output?\n"
            "3. Are cross-discipline dependencies (Structural <-> MEP <-> Schedule) ordered safely?\n"
            "4. Also extract the verified KPI metrics (decision_status, risk_score, estimated_cost_exposure_usd, net_schedule_delay_days).\n\n"
            f"RAW SPECIALIST EVIDENCE:\n{raw_evidence}\n\n"
            f"EXECUTIVE BRIEF TO AUDIT:\n{state['executive_brief']}"
        )
        verdict = _invoke_with_backoff(auditor_model, prompt)
        elapsed = round(time.perf_counter() - t0, 2)
        verdict_dict = verdict.model_dump()
        verdict_dict["round"] = state["revisions"] + 1
        verdict_dict["duration_sec"] = elapsed

        mark = "PASS" if verdict.passed else "FAIL (Revision Triggered)"
        update = {
            "latest_audit": verdict_dict,
            "audit_history": [verdict_dict],
            "trace": [
                f"[QA Auditor Round {verdict_dict['round']} · {elapsed}s] {mark} | "
                f"Decision={verdict.decision_status} | Risk={verdict.risk_score}/100 | "
                f"Notes: {verdict.defects_found}"
            ],
        }
        if not verdict.passed:
            update["revisions"] = state["revisions"] + 1
        return update

    def route_after_audit(state: ConstructionState):
        if state["latest_audit"].get("passed", True):
            return "done"
        if state["revisions"] > max_revisions:
            return "done"
        return "revise"

    # ------------------------------------------------------------------
    # Compile Graph
    # ------------------------------------------------------------------
    builder = StateGraph(ConstructionState)
    builder.add_node("triage_router", triage_router)
    for spec_key in SPECIALIST_META:
        builder.add_node(spec_key, make_specialist_node(spec_key))
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("qa_auditor", qa_auditor)

    builder.add_edge(START, "triage_router")
    builder.add_conditional_edges(
        "triage_router",
        dispatch_specialists,
        list(SPECIALIST_META.keys()),
    )
    for spec_key in SPECIALIST_META:
        builder.add_edge(spec_key, "synthesizer")
    builder.add_edge("synthesizer", "qa_auditor")
    builder.add_conditional_edges(
        "qa_auditor",
        route_after_audit,
        {"revise": "synthesizer", "done": END},
    )

    return builder.compile()


def compute_parallel_metrics(specialist_reports: list[dict], total_wall_sec: float) -> dict:
    """Compute sequential-equivalent vs. parallel wall-clock metrics for the specialist stage."""
    if not specialist_reports:
        return {
            "specialist_count": 0,
            "sequential_sum_sec": 0.0,
            "parallel_wall_sec": 0.0,
            "time_saved_sec": 0.0,
            "speedup_factor": 1.0,
            "total_pipeline_sec": round(total_wall_sec, 2),
        }
    durations = [float(r.get("duration_sec", 0.0)) for r in specialist_reports]
    seq_sum = round(sum(durations), 2)
    # Parallel specialist stage takes roughly max(durations)
    par_wall = round(max(durations), 2)
    saved = round(max(0.0, seq_sum - par_wall), 2)
    speedup = round(seq_sum / par_wall, 2) if par_wall > 0 else 1.0
    return {
        "specialist_count": len(specialist_reports),
        "sequential_sum_sec": seq_sum,
        "parallel_wall_sec": par_wall,
        "time_saved_sec": saved,
        "speedup_factor": speedup,
        "total_pipeline_sec": round(total_wall_sec, 2),
    }
