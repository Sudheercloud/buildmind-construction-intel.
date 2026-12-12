"""
BuildMind AI — Construction Intelligence Multi-Agent Platform (Streamlit App).

Powered by Groq (`openai/gpt-oss-120b`) + LangGraph:
- Level 1: Triage Router + Executive Synthesizer + QA Maker-Checker Auditor
- Level 2: 4 Parallel Specialized Tool-Using Agents (Structural, MEP, Cost/Schedule, EHS Safety)
"""

from __future__ import annotations

import json
import time

import streamlit as st

from src.agents import SPECIALIST_META
from src.config import GROQ_MODEL_ID, has_groq_key
from src.graph import build_construction_graph, compute_parallel_metrics
from src.scenarios import SCENARIOS

st.set_page_config(
    page_title="BuildMind AI | Construction Intelligence Platform",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .hero-box {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-left: 5px solid #F59E0B;
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #CBD5E1;
        margin-top: 0.25rem;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-stop { background: #7F1D1D; color: #FECACA; border: 1px solid #EF4444; }
    .badge-hold { background: #78350F; color: #FDE68A; border: 1px solid #F59E0B; }
    .badge-go   { background: #064E3B; color: #A7F3D0; border: 1px solid #10B981; }
    .spec-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _decision_badge_html(decision: str) -> str:
    d = decision.upper()
    if "STOP" in d:
        return f'<span class="badge badge-stop">🛑 {d}</span>'
    if "HOLD" in d:
        return f'<span class="badge badge-hold">⚠️ {d}</span>'
    return f'<span class="badge badge-go">✅ {d}</span>'


def _architecture_dot() -> str:
    return """
    digraph BuildMind {
        rankdir=TB;
        bgcolor="transparent";
        node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#475569", fontcolor="#F8FAFC", fillcolor="#1E293B"];
        edge [color="#94A3B8", penwidth=1.4];

        start [label="Site RFI / Incident Input", shape=oval, fillcolor="#0F172A"];
        router [label="Level 1: Triage Router\\n(Classify Severity & Dispatch)", fillcolor="#1D4ED8"];

        s1 [label="🏗️ Structural & Geotech\\n[Code + Maturity Tools]", fillcolor="#0F766E"];
        s2 [label="⚡ MEP & BIM Clash\\n[Clearance + Head-Loss Tools]", fillcolor="#0F766E"];
        s3 [label="📊 Cost & Critical-Path\\n[BOQ + LD Math Tools]", fillcolor="#0F766E"];
        s4 [label="🦺 EHS & Permit Gate\\n[OSHA + Stop-Work Tools]", fillcolor="#0F766E"];

        synth [label="Level 1: Executive Synthesizer\\n(Unified Recovery & RFI Brief)", fillcolor="#7C2D12"];
        audit [label="Maker-Checker QA Auditor\\n(Verify Tool Numbers & Safety Gates)", fillcolor="#6D28D9"];
        finish [label="Verified Command Brief", shape=oval, fillcolor="#065F46"];

        start -> router;
        router -> s1 [label="Send (Parallel)"];
        router -> s2 [label="Send (Parallel)"];
        router -> s3 [label="Send (Parallel)"];
        router -> s4 [label="Send (Parallel)"];
        s1 -> synth;
        s2 -> synth;
        s3 -> synth;
        s4 -> synth;
        synth -> audit;
        audit -> synth [label="FAIL -> Revise", color="#F59E0B", fontcolor="#FBBF24", style=dashed];
        audit -> finish [label="PASS", color="#10B981", fontcolor="#34D399"];
    }
    """


def _build_markdown_export(result: dict, metrics: dict) -> str:
    audit = result.get("latest_audit", {})
    lines = [
        f"# BuildMind AI — Construction Intelligence Report",
        f"**Project:** {result.get('project_name', '')}",
        f"**Detected Phase:** {result.get('detected_phase', '')} | **Severity:** {result.get('severity', '')}",
        f"**Gate Decision:** {audit.get('decision_status', 'N/A')} | **Risk Score:** {audit.get('risk_score', 'N/A')}/100",
        f"**Est. Financial Exposure:** ${audit.get('estimated_cost_exposure_usd', 0):,} | **Net Critical-Path Slip:** {audit.get('net_schedule_delay_days', 0)} days",
        f"**Parallel Speedup:** {metrics.get('speedup_factor', 1.0)}x ({metrics.get('parallel_wall_sec', 0)}s parallel vs {metrics.get('sequential_sum_sec', 0)}s sequential)",
        "",
        "---",
        "",
        result.get("executive_brief", ""),
        "",
        "---",
        "## Level-2 Specialist Findings",
    ]
    for rep in result.get("specialist_reports", []):
        lines.append(f"\n### {rep['icon']} {rep['label']} ({rep['duration_sec']}s)")
        lines.append(f"**Focus:** {rep['focus_instruction']}\n")
        if rep["tool_calls"]:
            lines.append("**Tool Calls:**")
            for tc in rep["tool_calls"]:
                lines.append(f"- `{tc['tool']}({tc['args']})` -> {tc['output']}")
        lines.append(f"\n{rep['analysis']}\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏗️ BuildMind AI")
    st.caption("AI Build Environment Platform · Construction Intelligence")

    key_ok = has_groq_key()
    if key_ok:
        st.success(f"Groq Connected · `{GROQ_MODEL_ID}`")
    else:
        st.error("`GROQ_API_KEY` not found in `.streamlit/secrets.toml` or `.env`.")

    st.divider()
    st.subheader("⚙️ Multi-Agent Controls")
    reasoning_effort = st.selectbox(
        "Model Reasoning Effort",
        options=["low", "medium", "high"],
        index=0,
        help="Controls gpt-oss-120b internal reasoning depth. 'low' gives fast parallel triage.",
    )
    max_revisions = st.slider(
        "Max QA Maker-Checker Revisions",
        min_value=1,
        max_value=2,
        value=1,
        help="Maximum reflection loops if QA Auditor rejects the synthesized brief.",
    )
    max_concurrency = st.select_slider(
        "Parallel Specialist Concurrency",
        options=[1, 2, 4],
        value=2,
        help="2 is recommended on Groq Free Tier (8K TPM limit); use 4 on Dev Tier for maximum speedup.",
    )

    st.divider()
    st.subheader("📋 Construction Scenarios")
    scenario_options = list(SCENARIOS.keys()) + ["Custom Site Scenario / Upload Log"]
    selected_scenario = st.selectbox("Choose a scenario", scenario_options, index=0)

    uploaded_text = ""
    if selected_scenario == "Custom Site Scenario / Upload Log":
        uploaded = st.file_uploader(
            "Optional: Upload Site Daily Log / RFI (.txt, .md, .csv)",
            type=["txt", "md", "csv", "log"],
        )
        if uploaded is not None:
            uploaded_text = uploaded.read().decode("utf-8", errors="replace")

    with st.expander("Why Multi-Agent Wins Here"):
        st.markdown(
            "- **Parallel Speedup**: 4 discipline specialists run concurrently via LangGraph `Send`.\n"
            "- **Isolated Tool Specialization**: Structural, MEP, BOQ/Cost, and EHS agents use only domain-specific calculators & standards.\n"
            "- **Zero Math Hallucination**: Cost & concrete maturity tools compute exact figures deterministically.\n"
            "- **Maker-Checker Gate**: QA Auditor catches omitted stop-work triggers or mismatched cost numbers before executive sign-off."
        )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-box">
  <div class="hero-title">🏗️ BuildMind AI — Construction Intelligence Command Center</div>
  <div class="hero-sub">
    2-Level Hierarchical Multi-Agent System (Router + Parallel Specialized Tool Agents + Maker-Checker QA Loop)
    running on <b>Groq · openai/gpt-oss-120b</b>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Scenario Inputs
# ---------------------------------------------------------------------------
if selected_scenario in SCENARIOS:
    preset = SCENARIOS[selected_scenario]
    default_project = preset["project_name"]
    default_phase = preset["phase"]
    default_budget = preset["budget_and_ld"]
    default_brief = preset["brief"]
else:
    default_project = "Metro Mixed-Use Commercial Complex"
    default_phase = "Superstructure & MEP Coordination"
    default_budget = "Contract Value: $110M | Liquidated Damages: $22,000/day | Remaining Float: 2 days"
    default_brief = uploaded_text or (
        "Describe your site incident, RFI clash, concrete pour readiness concern, or change order here..."
    )

col_a, col_b, col_c = st.columns([2, 1.3, 2.2])
with col_a:
    project_name = st.text_input("Project Name", value=default_project)
with col_b:
    phase_hint = st.text_input("Construction Phase", value=default_phase)
with col_c:
    budget_and_ld = st.text_input("Commercial & LD Terms", value=default_budget)

scenario_brief = st.text_area(
    "Site Situation / RFI / Change-Order Brief",
    value=default_brief,
    height=135,
)

run_clicked = st.button(
    "🚀 Run Multi-Agent Construction Intelligence",
    type="primary",
    use_container_width=True,
    disabled=not key_ok,
)

# ---------------------------------------------------------------------------
# Execution & Streaming Progress
# ---------------------------------------------------------------------------
if run_clicked:
    if not scenario_brief.strip():
        st.warning("Please enter a construction site scenario or upload a log first.")
        st.stop()

    initial_state = {
        "project_name": project_name.strip(),
        "project_phase_hint": phase_hint.strip(),
        "budget_and_ld": budget_and_ld.strip(),
        "scenario_brief": scenario_brief.strip(),
        "severity": "",
        "detected_phase": "",
        "routing_rationale": "",
        "dispatches": [],
        "specialist_reports": [],
        "executive_brief": "",
        "revisions": 0,
        "audit_history": [],
        "latest_audit": {},
        "trace": [],
    }

    graph = build_construction_graph(
        reasoning_effort=reasoning_effort,
        max_revisions=max_revisions,
    )

    accumulated_reports: list[dict] = []
    accumulated_audits: list[dict] = []
    accumulated_trace: list[str] = []
    final_state = dict(initial_state)

    t_start = time.perf_counter()
    with st.status("Orchestrating Multi-Agent Construction Team...", expanded=True) as status_box:
        for chunk in graph.stream(
            initial_state,
            config={"max_concurrency": max_concurrency},
            stream_mode="updates",
        ):
            for node_name, delta in chunk.items():
                if not isinstance(delta, dict):
                    continue
                # Merge delta into final_state
                for k, v in delta.items():
                    if k == "specialist_reports":
                        accumulated_reports.extend(v)
                    elif k == "audit_history":
                        accumulated_audits.extend(v)
                    elif k == "trace":
                        accumulated_trace.extend(v)
                        for line in v:
                            st.write(f"• {line}")
                    else:
                        final_state[k] = v

        final_state["specialist_reports"] = accumulated_reports
        final_state["audit_history"] = accumulated_audits
        final_state["trace"] = accumulated_trace
        total_wall = round(time.perf_counter() - t_start, 2)
        status_box.update(
            label=f"Analysis Complete in {total_wall}s ({len(accumulated_reports)} parallel specialists + QA verification)",
            state="complete",
            expanded=False,
        )

    metrics = compute_parallel_metrics(accumulated_reports, total_wall)
    st.session_state["last_result"] = final_state
    st.session_state["last_metrics"] = metrics

# ---------------------------------------------------------------------------
# Display Results
# ---------------------------------------------------------------------------
if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    metrics = st.session_state["last_metrics"]
    audit = res.get("latest_audit", {})
    decision = audit.get("decision_status", "CONDITIONAL HOLD")

    # Banner + Decision Badge
    st.markdown(
        f"**Triage Classification:** `{res.get('severity', 'HIGH')}` &nbsp;|&nbsp; "
        f"**Phase:** `{res.get('detected_phase', '')}` &nbsp;|&nbsp; "
        f"**Gate Decision:** {_decision_badge_html(decision)}",
        unsafe_allow_html=True,
    )
    if res.get("routing_rationale"):
        st.caption(f"**Router Rationale:** {res['routing_rationale']}")

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Gate Decision", decision)
    k2.metric("Risk Score", f"{audit.get('risk_score', 0)} / 100")
    k3.metric("Cost Exposure", f"${audit.get('estimated_cost_exposure_usd', 0):,}")
    k4.metric("Critical-Path Slip", f"{audit.get('net_schedule_delay_days', 0):.1f} days")
    k5.metric(
        "Parallel Speedup",
        f"{metrics['speedup_factor']}x",
        delta=f"-{metrics['time_saved_sec']}s saved vs sequential",
    )

    tab_brief, tab_specialists, tab_qa, tab_arch = st.tabs(
        [
            "📑 Executive Command Brief",
            "🔬 Level-2 Specialists & Tool Evidence",
            "🛡️ QA Maker-Checker & Telemetry",
            "🧩 Architecture & Export",
        ]
    )

    with tab_brief:
        st.markdown(res.get("executive_brief", "_No brief generated._"))

    with tab_specialists:
        st.caption(
            "Each Level-2 agent operated independently in parallel with isolated domain tools and prompts."
        )
        reports = res.get("specialist_reports", [])
        cols = st.columns(2)
        for idx, rep in enumerate(reports):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"### {rep['icon']} {rep['label']}")
                    st.caption(
                        f"⏱️ **{rep['duration_sec']}s** · Tools Called: **{len(rep['tool_calls'])}**"
                    )
                    st.info(f"**Router Focus:** {rep['focus_instruction']}")
                    st.markdown(rep["analysis"])
                    if rep["tool_calls"]:
                        with st.expander(f"Inspect {len(rep['tool_calls'])} Deterministic Tool Call(s)"):
                            for tc in rep["tool_calls"]:
                                st.markdown(f"**`{tc['tool']}`** args: `{tc['args']}`")
                                st.code(tc["output"], language="text")

    with tab_qa:
        col_left, col_right = st.columns([1.2, 1])
        with col_left:
            st.subheader("Maker-Checker Audit Rounds")
            for round_item in res.get("audit_history", []):
                verdict_label = "✅ PASSED" if round_item.get("passed") else "🔄 REVISION TRIGGERED"
                with st.container(border=True):
                    st.markdown(
                        f"**Round {round_item.get('round', 1)} — {verdict_label}** "
                        f"({round_item.get('duration_sec', 0)}s)"
                    )
                    st.write("**Checked Criteria:**")
                    for c in round_item.get("checked_criteria", []):
                        st.write(f"- {c}")
                    st.write(f"**Defects Found:** {round_item.get('defects_found', 'None')}")
                    if not round_item.get("passed"):
                        st.warning(f"**Revision Directive:** {round_item.get('revision_instruction', '')}")

        with col_right:
            st.subheader("Parallel vs. Sequential Latency")
            st.bar_chart(
                {
                    "Seconds": {
                        "Sequential Specialist Sum": metrics["sequential_sum_sec"],
                        "Parallel Wall-Clock Stage": metrics["parallel_wall_sec"],
                        "Full Pipeline Total": metrics["total_pipeline_sec"],
                    }
                }
            )
            st.subheader("Execution Trace")
            for step in res.get("trace", []):
                st.text(step)

    with tab_arch:
        c_arch1, c_arch2 = st.columns([1.3, 1])
        with c_arch1:
            st.subheader("LangGraph 2-Level Multi-Agent Topology")
            st.graphviz_chart(_architecture_dot())
        with c_arch2:
            st.subheader("Multi-Agent Design Benefits")
            st.markdown(
                """
1. **Parallel Execution Speedup**: Instead of waiting sequentially for 4 long discipline reviews, LangGraph `Send` fans out all selected Level-2 agents concurrently.
2. **Tool & Prompt Specialization**: Structural, MEP, BOQ/Cost, and EHS agents each see *only* their 2 domain tools, eliminating tool confusion.
3. **Grounded Engineering & Commercial Math**: Concrete maturity, hydraulic head-loss, standby burn, LD exposure, and OSHA stop-work gates are computed deterministically.
4. **Maker-Checker Quality Gate**: The QA Auditor cross-verifies the synthesized brief against raw tool outputs and triggers an automatic reflection loop if any safety gate or dollar figure drifts.
"""
            )
            st.subheader("Export Intelligence Package")
            md_report = _build_markdown_export(res, metrics)
            st.download_button(
                "⬇️ Download Executive Report (.md)",
                data=md_report,
                file_name="buildmind_construction_brief.md",
                mime="text/markdown",
                use_container_width=True,
            )
            json_payload = json.dumps({"metrics": metrics, "state": res}, indent=2)
            st.download_button(
                "⬇️ Download Full Telemetry (.json)",
                data=json_payload,
                file_name="buildmind_telemetry.json",
                mime="application/json",
                use_container_width=True,
            )
else:
    st.info(
        "Select a Construction Scenario in the sidebar (or enter your own RFI / site log) and click "
        "**Run Multi-Agent Construction Intelligence** to watch the 2-level agent team execute in parallel."
    )
