"""Streamlit App Automated UI & Interaction Tests.

Built using Streamlit's first-party in-process testing framework: `st.testing.v1.AppTest`.
Tests cover navigation, real governance metrics in sidebar, persona switching (P-01..P-05),
What-If counterfactual simulation, AI retention copilot + FR-7 Markdown export brief,
batch processing work queue (incl. 4-tier priority & invalid CSV handling), and
Executive Governance diagnostics (KPIs, tradeoff/calibration/ROC/SHAP charts, PSI drift).
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.services.inference_service import get_inference_service

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_ENTRYPOINT = str((REPO_ROOT / "app.py").resolve())
REPORT_PATH = REPO_ROOT / "models" / "model_governance_report.json"
PARQUET_PATH = REPO_ROOT / "data" / "telco_churn.parquet"


@pytest.fixture
def app_runner():
    """Initializes and runs the main Streamlit application entrypoint."""
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=25).run()
    assert not at.exception, f"App crashed on startup: {at.exception}"
    return at


@pytest.fixture
def governance_report():
    with REPORT_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _all_rendered_text(at: AppTest) -> str:
    """Collect visible text from markdown, html, info, warning, caption, and error nodes."""
    chunks: list[str] = []
    for attr in ("markdown", "caption", "info", "warning", "error", "success"):
        for elem in getattr(at, attr, []):
            val = getattr(elem, "value", "")
            if val:
                chunks.append(str(val))
    for elem in at.get("html"):
        body = getattr(getattr(elem, "proto", None), "body", "")
        if body:
            chunks.append(str(body))
    return "\n".join(chunks)


def test_main_app_navigation_and_default_page(app_runner, governance_report):
    """Main navigation loads profiler and displays real threshold/AUC (no hardcoded 0.8447)."""
    at = app_runner
    inf_svc = get_inference_service()
    assert not at.exception

    # Verify Sidebar components
    sidebar_subheaders = [s.value for s in at.sidebar.subheader]
    assert any("Status Sistem ML" in s for s in sidebar_subheaders)
    assert any("Quick Preset Persona" in s for s in sidebar_subheaders)

    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    expected_auc = f"{governance_report['metrics']['test_auc']:.4f}"
    expected_tau = f"{inf_svc.optimal_threshold:.2f}"
    assert "0.8447" not in sidebar_md
    assert expected_auc in sidebar_md
    assert expected_tau in sidebar_md

    # Verify Profiler subheader on default page
    subheaders = [s.value for s in at.subheader]
    assert any("Profil Risiko Pelanggan" in s for s in subheaders)


def test_profiler_persona_selection(app_runner):
    """Switching through all benchmark personas (P-01..P-05, incl. P-04) runs cleanly."""
    at = app_runner
    persona_select = at.sidebar.selectbox(key="selected_persona_name")
    assert persona_select is not None

    persona_options = [opt for opt in persona_select.options if opt != "Custom Input"]
    assert len(persona_options) == 5
    assert any(opt.startswith("P-04") for opt in persona_options)

    for opt in persona_options:
        persona_select = at.sidebar.selectbox(key="selected_persona_name")
        persona_select.select(opt).run()
        assert not at.exception, f"Exception on persona {opt}: {at.exception}"


def test_profiler_whatif_simulation(app_runner):
    """Counterfactual What-If sandbox fragment updates cleanly."""
    at = app_runner

    contract_sim = at.selectbox(key="whatif_contract")
    assert contract_sim is not None
    assert "Two year" in contract_sim.options
    contract_sim.select("Two year").run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_profiler_copilot_generation_and_export_brief(app_runner, monkeypatch):
    """Copilot generates a plan, persists it in session state, and renders FR-7 Export Brief."""
    from src.services.agent_service import AgentService
    from src.services.schemas import RetentionPlan

    dummy_plan = RetentionPlan(
        root_cause_diagnosis="Kontrak bulanan berisiko tinggi tanpa proteksi online.",
        recommended_package_name="Annual Security Retention Bundle",
        incentive_cost_usd=15.0,
        simulated_churn_prob=0.25,
        risk_reduction_pct=55.0,
        projected_net_value_usd=45.0,
        outreach_script="Halo, kami menghargai loyalitas Anda bersama layanan kami.",
        confidence_level="HIGH",
        generation_source="HEURISTIC_FALLBACK",
        selected_perk_id="PERK-TECH-SEC-BUNDLE",
        is_observational_proxy=True,
    )
    monkeypatch.setattr(AgentService, "generate_retention_plan", lambda self, p, d=None: dummy_plan)

    at = app_runner
    gen_btn = at.button(key="btn_gen_plan")
    assert gen_btn is not None
    gen_btn.click().run()
    assert not at.exception

    assert "latest_retention_plan" in at.session_state
    download_buttons = at.get("download_button")
    assert any(getattr(btn, "key", None) == "btn_export_brief" for btn in download_buttons)


def test_batch_queue_page_sample_processing(app_runner):
    """Page 2 loads sample Parquet batch, renders 4-tier priority queue, and filters cleanly."""
    at = app_runner
    at.switch_page("pages/2_batch_queue.py").run()
    assert not at.exception

    subheaders = [s.value for s in at.subheader]
    assert any("Batch Churn Analysis" in s for s in subheaders)

    btn_sample = at.button(key="btn_load_sample")
    assert btn_sample is not None
    btn_sample.click().run()
    assert not at.exception

    # Dataframe rendered with priority_tier column and valid 4-tier labels
    assert len(at.dataframe) > 0
    table_df = at.dataframe[0].value
    assert "priority_tier" in table_df.columns
    valid_tiers = {
        "P1 - Kritis (High Value)",
        "P2 - Prioritas Tinggi",
        "P3 - Waspada (Intervene)",
        "P4 - Monitoring Rutin",
    }
    assert set(table_df["priority_tier"].unique()).issubset(valid_tiers)
    assert len(table_df["priority_tier"].unique()) >= 2

    # Verify full Parquet dataset exercises all 4 priority tiers
    full_df = pd.read_parquet(PARQUET_PATH)
    at.session_state["batch_df"] = full_df
    at.run()
    assert not at.exception
    full_tiers = set(at.dataframe[0].value["priority_tier"].unique())
    assert full_tiers == valid_tiers

    # Test filtering
    filter_box = at.selectbox(key="batch_risk_filter")
    assert filter_box is not None
    filter_box.select("HIGH_RISK").run()
    assert not at.exception


def test_batch_queue_invalid_csv_upload_error(app_runner):
    """Uploading an invalid CSV displays an error without crashing or polluting batch_df."""
    at = app_runner
    at.switch_page("pages/2_batch_queue.py").run()
    assert not at.exception

    uploader = next(u for u in at.get("file_uploader") if getattr(u, "key", None) == "batch_file_uploader")
    bad_csv = b"customerID,MonthlyCharges\nBAD-CUST-1,75.0\n"
    uploader.upload("invalid_batch.csv", bad_csv, "text/csv").run()

    assert not at.exception
    assert len(at.error) > 0
    error_text = "\n".join(e.value for e in at.error).lower()
    assert "tidak valid" in error_text or "missing required" in error_text


def test_governance_page_rendering(app_runner, governance_report):
    """Page 3 renders real KPIs, tradeoff curve, calibration, ROC, global SHAP, and PSI drift."""
    at = app_runner
    at.switch_page("pages/3_governance.py").run()
    assert not at.exception

    subheaders = [s.value for s in at.subheader]
    assert any("Executive Governance" in s for s in subheaders)

    rendered = _all_rendered_text(at)
    expected_auc = f"{governance_report['metrics']['test_auc']:.4f}"
    expected_tau = f"{governance_report['metadata']['optimal_threshold']:.2f}"
    ev_profit = f"${governance_report['policies']['customer_specific_ev']['net_profit']:,.2f}"
    assert expected_auc in rendered
    assert expected_tau in rendered
    assert ev_profit in rendered

    # Tradeoff curve + Reliability diagram + ROC curve + Global SHAP = 4 Plotly charts
    plotly_charts = at.get("plotly_chart")
    assert len(plotly_charts) >= 4

    # Toggle tradeoff curve source to OOF
    curve_radio = at.radio(key="gov_curve_source")
    assert curve_radio is not None
    curve_radio.set_value("Out-of-Fold CV (OOF)").run()
    assert not at.exception

    # Absent batch_df shows clean PSI info message
    assert any("Belum ada data batch dianalisis" in i.value for i in at.info)

    # With batch_df populated, PSI drift monitor computes and renders drift table
    sample_df = pd.read_parquet(PARQUET_PATH).head(200)
    at.session_state["batch_df"] = sample_df
    at.run()
    assert not at.exception
    rendered_with_psi = _all_rendered_text(at)
    assert any(status in rendered_with_psi for status in ("LOW_DRIFT", "MODERATE_DRIFT", "HIGH_DRIFT"))
    assert len(at.dataframe) >= 1
