"""Realistic Construction Intelligence scenarios for testing and demoing BuildMind AI."""

from __future__ import annotations

SCENARIOS: dict[str, dict[str, str]] = {
    "1. Substructure Dewatering & Podium Riser Clash (Critical)": {
        "project_name": "Meridian Commercial Tower 2 (38 Floors, PT Podium)",
        "phase": "Substructure & Podium Core",
        "budget_and_ld": "Contract Value: $142M | Liquidated Damages: $28,000/day | Remaining Float on Podium Pour: 2 days",
        "brief": (
            "During excavation for Piling Zone B at Tower 2 (-9.5m depth), crews encountered unexpected "
            "groundwater seepage (est. 180 L/min) and a 2.4m soft saturated clay pocket adjacent to the "
            "east shoring wall. Simultaneously, the MEP contractor submitted urgent RFI-412 requesting to "
            "shift the main DN300 Chilled Water (CHW) riser shaft horizontally by 1.35m through the "
            "Level 2 Post-Tensioned (PT) Podium Slab to clear an electrical busduct conflict. "
            "The Level 2 PT Podium concrete pour (320 m3, M45 grade, ambient 35C) is scheduled in 4 days, "
            "with 38 multi-trade workers currently mobilized in Zone B. No municipal dewatering discharge "
            "permit is active yet, and shoring deflection sensors haven't been re-baselined since seepage started."
        ),
    },
    "2. High-Rise Curtain-Wall Crane Wind-Stop & Recovery": {
        "project_name": "Aurelia Mixed-Use Skybridge (52 Floors)",
        "phase": "Facade & Superstructure",
        "budget_and_ld": "Contract Value: $210M | Liquidated Damages: $35,000/day | Remaining Float: 1 day",
        "brief": (
            "Sustained coastal gusts reached 54 km/h over the past 72 hours, forcing Tower Crane TC-01 "
            "to remain weather-vaned and halting installation of 48 unitized glass curtain-wall panels "
            "(520 kg each) on Floors 31-34. Weather forecast predicts gusts easing to 38 km/h tomorrow, "
            "and the facade subcontractor wants to run double-shift hoisting immediately to protect the "
            "interior drywall start date. However, perimeter fire-stopping safing and FCU chilled-beam "
            "brackets on Floor 30 have 40mm tolerance conflicts reported by site QA, and the crane mast "
            "tie-back anchor bolts at Floor 28 have not been torque-checked post-storm. 24 facade and "
            "MEP workers are on standby."
        ),
    },
    "3. Hyperscale Data Center Cooling & Power Density Upgrade (RFI)": {
        "project_name": "Nexus AI Hyperscale Data Hall B (24 MW)",
        "phase": "MEP Rough-In & Structural Fit-Out",
        "budget_and_ld": "Contract Value: $96M | Liquidated Damages: $42,000/day | Remaining Float: 4 days",
        "brief": (
            "The hyperscale tenant issued Change Order CO-19 upgrading Hall B server halls from 15 kW/rack "
            "air-cooled to 36 kW/rack direct-to-chip liquid cooling, adding 6 rooftop modular chiller skids "
            "and dual DN250 stainless-steel CDU distribution manifolds above the white-space structural slab. "
            "The structural metal-deck composite slab has already been poured (cured 6 days at 24C, 210 m3, "
            "M40 grade) and 22 MEP welders are scheduled to start overhead hot-work manifold hangers "
            "tomorrow morning. Fire-protection mains and MV busducts share the main Level 1 corridor."
        ),
    },
    "4. Long-Span Transfer Truss Deflection & Weld Hold": {
        "project_name": "Civic Transit Concourse & Terminal Roof",
        "phase": "Structural Steel Erection",
        "budget_and_ld": "Contract Value: $78M | Liquidated Damages: $18,000/day | Remaining Float: 3 days",
        "brief": (
            "Survey monitoring after de-propping Bay 4 of the 42m long-span steel transfer truss detected "
            "excessive mid-span deflection of 138mm (exceeding the L/360 limit of 116mm under dead load). "
            "Additionally, ultrasonic testing (UT) records for 4 primary bottom-chord splice welds are "
            "incomplete, yet the concrete subcontractor has booked 180 m3 of composite deck concrete "
            "for placement in 48 hours and 30 crew members are mobilized. Welding crews request an "
            "overnight hot-work permit adjacent to temporary polyester weather enclosures."
        ),
    },
}
