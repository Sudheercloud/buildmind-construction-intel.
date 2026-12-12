# 🏗️ BuildMind AI — Construction Intelligence Platform

A 2-level hierarchical multi-agent **Construction Intelligence Platform** for the **AI Build Environment** domain, powered by **Groq (`openai/gpt-oss-120b`)**, **LangGraph**, and **Streamlit**.

---

## 🎯 Complex Domain Problem Solved

On complex commercial, infrastructure, and hyperscale construction sites, a single Request for Information (RFI), unexpected geotechnical discovery, weather stoppage, or tenant change order spans **multiple conflicting engineering and commercial disciplines**:
- **Structural & Geotech** (soil stability, concrete curing maturity, PT tendon scans, steel deflection)
- **MEP & BIM Coordination** (chilled-water/busduct clearances, hydraulic head-loss, slab penetrations)
- **Cost & Critical-Path Schedule** (standby crew/crane burn, total float consumption, Liquidated Damages)
- **EHS & Statutory Permits** (OSHA excavation shoring, crane wind limits, hot-work & dewatering permits)

A single LLM prompt fails here because it mixes up standards, hallucinates cost/schedule math, and misses cross-discipline safety gates.

---

## 🧩 Multi-Agent Architecture & Benefits

BuildMind AI combines **four multi-agent patterns**:
1. **Router Pattern (`triage_router`)**: Classifies site risk severity and dynamically selects which Level-2 specialists must investigate, writing tailored focus instructions.
2. **Orchestrator-Workers (`Send` Parallel Fan-Out)**: Dispatches selected specialists concurrently in a single LangGraph superstep.
3. **Specialized Level-2 Tool Agents**: Four independent ReAct agents (`structural_specialist`, `mep_specialist`, `cost_schedule_specialist`, `ehs_safety_specialist`), each restricted to its own deterministic engineering/cost/safety tools and prompt.
4. **Maker-Checker Reflection Loop (`synthesizer` ↔ `qa_auditor`)**: The Executive Synthesizer builds the unified recovery plan and RFI directive; the QA Auditor verifies every cost number, schedule figure, and EHS stop-work gate against raw tool outputs and triggers automatic revisions if defects are found.

### Concrete Benefits
- **Parallel Speedup**: 4 discipline reviews execute concurrently (`~2.5x–3.5x` faster than sequential).
- **Zero Math Hallucination**: Concrete maturity %, hydraulic friction loss, standby burn, and LD exposure are calculated deterministically by Python tools.
- **Higher Decision Reliability**: Maker-Checker auditing prevents omitted safety stop-work triggers or contradictory numbers.
- **Process Automation**: Automates multi-hour cross-discipline RFI triage into a structured, exportable Command Brief.

---

## 🚀 Run Locally

```powershell
# Using uv (recommended)
uv sync
uv run streamlit run app.py
```

Or with Python `venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Secrets are loaded automatically from `.streamlit/secrets.toml` (for Streamlit) or `.env` (for CLI/tests).

---

## ☁️ Deploy to GitHub & Streamlit Community Cloud

### 1. Push to GitHub
If not already pushed, create a GitHub repo and push:

```powershell
# Using GitHub CLI (after `gh auth login`)
gh repo create buildmind-construction-intel --public --source=. --remote=origin --push
```

Or connect an existing empty GitHub repo:

```powershell
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git branch -M main
git push -u origin main
```

> **Security check:** `.streamlit/secrets.toml` and `.env` are excluded in `.gitignore` so API keys are never pushed to GitHub.

### 2. Deploy on Streamlit Cloud
1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → select your repository, branch (`main`), and main file path: `app.py`.
3. Open **Advanced settings** → **Secrets**, and paste:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Click **Deploy!**
"# buildmind-construction-intel." 
