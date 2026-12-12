"""
Domain Knowledge Base & Deterministic Engineering Tools for BuildMind AI.

Subdomain: Construction Intelligence Platform (Build Environment).
Each Level-2 specialist agent receives ONLY the tools relevant to its discipline
so tools remain focused and engineering/cost math is deterministic, not guessed.
"""

from __future__ import annotations

from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# 1. Structural & Geotechnical Knowledge Base
# ---------------------------------------------------------------------------
STRUCTURAL_STANDARDS: dict[str, str] = {
    "groundwater": (
        "Geotechnical & Dewatering Rule (IS 9759 / ACI 336): Active groundwater seepage "
        "in cohesive soft clay pockets reduces allowable bearing capacity by 25-40% and "
        "causes pile necking or slurry contamination. Mandatory action: wellpoint or sump "
        "dewatering to >=0.5m below excavation toe, install temporary sheet-pile/secant "
        "shoring verification, and perform dynamic pile integrity (PIT) + SPT check before "
        "pouring pile caps."
    ),
    "curing": (
        "Concrete Curing & Stripping Rule (IS 456 / ACI 318): Structural slabs >4.5m span "
        "require >=70% f'c before reshoring removal (typically 7-14 days depending on OPC/PPC "
        "blend and ambient temperature). Post-tensioned (PT) podium slabs MUST reach >=75% f'c "
        "(verified by field-cured cylinders/maturity sensors) prior to stressing."
    ),
    "penetration": (
        "Slab Core & Sleeve Rule (ACI 318 / BS 8110): Shifting MEP openings >300mm within "
        "a two-way flat slab or PT podium slab risks severing bonded/unbonded tendons or "
        "punching-shear perimeter around columns. Requires Ground Penetrating Radar (GPR) "
        "tendon scan, FEA punching-shear re-check, and Structural Engineer of Record (SEOR) "
        "signed RFI approval prior to any core cutting."
    ),
    "crane_wind": (
        "Tower Crane & Facade Rigging Structural Rule (EN 14439 / ASME B30.3): High-rise "
        "curtain-wall unitized panels (>400 kg) impose dynamic uplift and sail-area loads "
        "on tie-in anchors. After high-wind stoppages, inspect mast tie-back bolts, slab "
        "embed plates, and wind-vane calibration before resuming hoisting."
    ),
    "steel_weld": (
        "Long-Span Steel Truss & Weld Rule (AWS D1.1 / AISC 360): Deflection exceeding L/360 "
        "under dead load or incomplete ultrasonic testing (UT) on primary tension chords "
        "requires immediate load-path lock (temporary shoring towers), 100% NDT/UT re-inspection, "
        "and camber correction review before composite deck concrete placement."
    ),
    "data_center": (
        "Data Center Structural Slab & Equipment Load Rule: Upgrading power density (e.g., 15kW "
        "to 35kW/rack + liquid cooling manifolds) increases floor live load from 12 kPa to "
        "18-24 kPa and adds heavy UPS/chiller roof skid point loads. Requires slab-on-metal-deck "
        "shear stud verification and localized carbon-fiber (CFRP) or steel beam strengthening."
    ),
}


@tool
def lookup_structural_codes(topic: str) -> str:
    """Look up structural, geotechnical, concrete curing, slab penetration, steel weld,
    or crane tie-in engineering standards.
    Topics: groundwater, curing, penetration, crane_wind, steel_weld, data_center."""
    query = topic.lower()
    matches = [val for key, val in STRUCTURAL_STANDARDS.items() if key in query or query in val.lower()]
    if not matches:
        return (
            f"No exact structural standard match for '{topic}'. "
            f"Available topics: {', '.join(STRUCTURAL_STANDARDS.keys())}"
        )
    return "\n\n".join(matches)


@tool
def calculate_concrete_and_structural_margin(
    volume_m3: float = 100.0,
    grade: str = "M40",
    temp_c: float = 25.0,
    days_elapsed: float = 7.0,
) -> str:
    """Calculate estimated concrete strength gain percentage, thermal cracking risk,
    and safe formwork/post-tension readiness window."""
    # Simplified maturity-curve approximation for deterministic engineering triage
    temp_factor = max(0.55, min(1.35, (temp_c + 5.0) / 28.0))
    effective_days = max(0.0, days_elapsed) * temp_factor
    if effective_days <= 0:
        pct_strength = 0.0
    elif effective_days < 3:
        pct_strength = round(min(48.0, effective_days * 16.0), 1)
    elif effective_days < 7:
        pct_strength = round(min(74.0, 48.0 + (effective_days - 3) * 6.5), 1)
    elif effective_days < 14:
        pct_strength = round(min(90.0, 74.0 + (effective_days - 7) * 2.2), 1)
    else:
        pct_strength = round(min(100.0, 90.0 + (effective_days - 14) * 0.7), 1)

    mass_risk = "HIGH (thermal gradient >20C likely; require ice/chilled mix & thermocouples)" if volume_m3 >= 250 or temp_c >= 34 else "MODERATE/LOW"
    pt_ready = "YES (>=75% f'c threshold)" if pct_strength >= 75.0 else f"NO (at {pct_strength}%; wait until >=75% f'c verified by cylinder break)"

    return (
        f"Grade: {grade} | Volume: {volume_m3:.1f} m3 | Ambient: {temp_c:.1f} C | "
        f"Elapsed: {days_elapsed:.1f} days -> Estimated Strength: {pct_strength}% f'c. "
        f"Post-Tension / Strip Ready: {pt_ready}. Thermal Cracking Risk: {mass_risk}."
    )


# ---------------------------------------------------------------------------
# 2. MEP & Clash Coordination Knowledge Base
# ---------------------------------------------------------------------------
MEP_STANDARDS: dict[str, str] = {
    "chilled_water": (
        "Chilled Water Riser & Shaft Standard (ASHRAE / CIBSE): DN250-DN400 insulated CHW risers "
        "require >=150mm side clearance for valve actuation, expansion loops/anchors every 3-4 floors, "
        "and >=300mm separation from MV electrical busducts. Shifting a riser >1.0m breaks vertical "
        "stack alignment and requires offset elbows, adding friction head and slab sleeve coordination."
    ),
    "electrical_busduct": (
        "Electrical Busduct & Switchgear Separation (NEC / IEC 60364): Main LV/MV risers require "
        "waterproof curb (100mm) around floor penetrations and zero wet-pipe routing directly overhead "
        "(NFPA/NEC dedicated electrical space). Any water/CHW pipe shift toward an electrical room "
        "requires drip-shield + fire-rated barrier."
    ),
    "fire_protection": (
        "Fire & Life Safety Riser Coordination (NFPA 13 / NBC Part 4): Main sprinkler risers and "
        "smoke-extract shafts cannot be reduced below hydraulic design cross-section. Shifting a shaft "
        "requires BIM Navisworks clash check (LOD 400), firestop UL-listed assembly update, and Fire Marshal sign-off."
    ),
    "data_center_cooling": (
        "High-Density Data Center MEP Rule (ASHRAE TC 9.9): Moving from air-cooled (15kW) to "
        "direct-to-chip liquid cooling (35kW+/rack) requires secondary CDU loops, stainless steel "
        "manifolds, leak-detection containment, and N+1 UPS/generator capacity re-validation."
    ),
    "facade_interface": (
        "Facade & Perimeter MEP Interface: Curtain-wall slab-edge anchors occupy the outer 250mm "
        "perimeter zone. Perimeter FCU/chilled-beam piping and fire-stopping safing must maintain "
        "50mm thermal movement tolerance from mullion brackets."
    ),
}


@tool
def lookup_mep_clearances(system_type: str) -> str:
    """Look up MEP coordination clearances, shaft rules, and BIM clash standards.
    Topics: chilled_water, electrical_busduct, fire_protection, data_center_cooling, facade_interface."""
    query = system_type.lower()
    matches = [val for key, val in MEP_STANDARDS.items() if key in query or query in val.lower()]
    if not matches:
        return (
            f"No exact MEP rule for '{system_type}'. "
            f"Available topics: {', '.join(MEP_STANDARDS.keys())}"
        )
    return "\n\n".join(matches)


@tool
def check_mep_clash_and_reroute(
    shift_m: float = 1.0,
    diameter_mm: int = 250,
    system: str = "CHW Riser",
) -> str:
    """Evaluate MEP riser/duct reroute feasibility, hydraulic pressure penalty, and BIM LOD 400 clash risk."""
    # Minimum sleeve + insulation diameter roughly diameter_mm + 120mm
    sleeve_mm = diameter_mm + 120
    extra_elbows = 2 if shift_m > 0.25 else 0
    # Approximate equivalent friction penalty in kPa for two 45/90 deg bends + horizontal run
    pressure_loss_kpa = round((shift_m * 1.8) + (extra_elbows * 4.5), 1)
    clash_severity = (
        "CRITICAL CLASH RISK (Horizontal offset >1.0m crosses primary slab beams/PT tendons & requires BIM re-signoff)"
        if shift_m >= 1.0
        else "MODERATE (Localized sleeve shift; verify rebar/beam zone)"
    )
    return (
        f"System: {system} (DN{diameter_mm}, required slab sleeve ~{sleeve_mm}mm) | "
        f"Requested Shift: {shift_m:.2f}m -> Adds {extra_elbows} offset bends, "
        f"est. +{pressure_loss_kpa} kPa static head loss. Assessment: {clash_severity}."
    )


# ---------------------------------------------------------------------------
# 3. Cost, BOQ & Schedule Critical-Path Tools
# ---------------------------------------------------------------------------
COMMERCIAL_RATES: dict[str, str] = {
    "dewatering": "Wellpoint dewatering setup + 24/7 pumps: $4,800 mobilization + $1,450/day operating; sheet-pile shoring mobilization: $28,000-$45,000.",
    "concrete_rework": "Hydro-demolition & rebar splicing: $1,850/m3; GPR slab tendon scanning: $2,200/mobilization; Structural Engineer RFI fast-track: $3,500.",
    "mep_reroute": "DN300 CHW riser offset fabrication (insulated + valves + BIM update): $14,500-$24,000 per riser bay; Electrical busduct shield/reroute: $18,000-$32,000.",
    "standby_burn": "Mixed multi-trade crew standby (25 workers + supervision): $7,500/day; Tower crane idle lease + operator standby: $3,200/day; General Conditions site overhead: $6,000/day.",
    "liquidated_damages": "Commercial high-rise / data center benchmark Liquidated Damages (LD): $15,000 to $45,000 per calendar day past contractual Substantial Completion.",
    "acceleration": "Double-shift / weekend acceleration recovery premium: +35% labor premium (~$4,200/day per trade crew) to recover 0.5-0.75 days per shift.",
}


@tool
def lookup_commercial_rates(cost_category: str) -> str:
    """Look up benchmark construction unit rates, crew standby burn rates, and LD clauses.
    Categories: dewatering, concrete_rework, mep_reroute, standby_burn, liquidated_damages, acceleration."""
    query = cost_category.lower()
    matches = [f"{k}: {v}" for k, v in COMMERCIAL_RATES.items() if k in query or query in v.lower()]
    if not matches:
        return (
            f"No exact rate category for '{cost_category}'. "
            f"Categories: {', '.join(COMMERCIAL_RATES.keys())}"
        )
    return "\n".join(matches)


@tool
def calculate_cost_and_schedule_impact(
    rework_usd: float = 0.0,
    standby_days: float = 0.0,
    crew_count: int = 20,
    daily_ld_usd: float = 15000.0,
    float_days: float = 2.0,
) -> str:
    """Deterministic cost & critical-path schedule impact calculator.
    Computes standby burn, net critical-path delay after total float, LD exposure, and total financial exposure."""
    # Benchmark daily burn: $300/worker-day + $6,000 site GC overhead if active delay
    daily_labor_burn = crew_count * 300.0
    gc_overhead_per_day = 6000.0 if standby_days > 0 else 0.0
    total_standby_cost = round(standby_days * (daily_labor_burn + gc_overhead_per_day), 2)

    critical_slip_days = round(max(0.0, standby_days - max(0.0, float_days)), 1)
    ld_exposure = round(critical_slip_days * max(0.0, daily_ld_usd), 2)
    total_exposure = round(rework_usd + total_standby_cost + ld_exposure, 2)

    return (
        f"Direct Rework: ${rework_usd:,.0f} | "
        f"Standby Burn ({standby_days:.1f}d x {crew_count} crew + GC): ${total_standby_cost:,.0f} | "
        f"Float Consumed: {min(standby_days, max(0.0, float_days)):.1f}d | "
        f"Net Critical-Path Slip: {critical_slip_days:.1f} days | "
        f"Liquidated Damages Exposure: ${ld_exposure:,.0f} | "
        f"TOTAL FINANCIAL EXPOSURE: ${total_exposure:,.0f}"
    )


# ---------------------------------------------------------------------------
# 4. EHS (Safety), Environmental & Permit Tools
# ---------------------------------------------------------------------------
EHS_REGULATIONS: dict[str, str] = {
    "excavation": (
        "OSHA 1926 Subpart P (Excavations): Any trench/pit >=1.5m (5 ft) with groundwater seepage "
        "MUST have engineered shoring/sloping, daily Competent Person soil inspection, and active "
        "dewatering before worker entry. Spoil piles >=0.6m (2 ft) from edge."
    ),
    "crane": (
        "OSHA 1926.1400 / ASME B30.3 (Cranes): Suspend suspended-panel hoisting when sustained wind "
        "exceeds 32-45 km/h (20-28 mph for large glass curtain-wall units) or gusts exceed crane OEM "
        "chart limit (typically 56-64 km/h). Require signed wind-resumption checklist."
    ),
    "hot_work": (
        "NFPA 51B / OSHA 1926.352 (Hot Work & Welding): Cutting/welding near MEP shafts or steel "
        "trusses requires active Hot Work Permit, 11m (35 ft) combustible clearance, fire-watch "
        "for 60 minutes post-work, and verified ventilation."
    ),
    "confined_space": (
        "OSHA 1926 Subpart AA (Confined Space): Deep pile caps, risers, or closed sumps require "
        "continuous 4-gas atmospheric monitoring (O2, LEL, CO, H2S), rescue tripod, and attendant."
    ),
    "environmental": (
        "Environmental Dewatering Discharge Permit: Groundwater pumped from urban excavations cannot "
        "enter municipal storm drains untreated; requires silt-settlement weir tank, turbidity testing "
        "(<50 NTU), and municipal dewatering discharge permit."
    ),
}


@tool
def lookup_ehs_regulations(hazard_topic: str) -> str:
    """Look up OSHA / NFPA / Environmental construction safety regulations and permit requirements.
    Topics: excavation, crane, hot_work, confined_space, environmental."""
    query = hazard_topic.lower()
    matches = [val for key, val in EHS_REGULATIONS.items() if key in query or query in val.lower()]
    if not matches:
        return (
            f"No exact EHS rule for '{hazard_topic}'. "
            f"Available topics: {', '.join(EHS_REGULATIONS.keys())}"
        )
    return "\n\n".join(matches)


@tool
def evaluate_stop_work_gate(
    severity: str = "HIGH",
    permit_active: bool = True,
    shoring_verified: bool = True,
    wind_kmh: float = 15.0,
) -> str:
    """Deterministic EHS Stop-Work & Permit Gate evaluator."""
    sev = severity.strip().upper()
    reasons = []
    if not shoring_verified:
        reasons.append("engineering shoring/structural lockout NOT verified")
    if not permit_active:
        reasons.append("active statutory/site permit missing")
    if wind_kmh >= 45.0:
        reasons.append(f"wind speed {wind_kmh:.0f} km/h exceeds 45 km/h panel-hoist limit")

    if sev == "CRITICAL" or len(reasons) >= 2:
        status = "MANDATORY STOP-WORK IN AFFECTED ZONE"
    elif len(reasons) == 1 or sev == "HIGH":
        status = "CONDITIONAL HOLD (Permit & Field Verification Required Before Execution)"
    else:
        status = "CLEARED WITH STANDARD PPE & TOOLBOX CONTROLS"

    reason_text = "; ".join(reasons) if reasons else "all primary safety gates verified"
    return f"EHS Gate Decision: {status} | Trigger Factors: {reason_text}"


# Grouped toolsets for strict Level-2 specialization
STRUCTURAL_TOOLS = [lookup_structural_codes, calculate_concrete_and_structural_margin]
MEP_TOOLS = [lookup_mep_clearances, check_mep_clash_and_reroute]
COST_SCHEDULE_TOOLS = [lookup_commercial_rates, calculate_cost_and_schedule_impact]
EHS_TOOLS = [lookup_ehs_regulations, evaluate_stop_work_gate]
