"""Shared services, state management, and sidebar rendering for Streamlit pages."""

import json
from pathlib import Path
import streamlit as st

from src.services.agent_service import AgentService
from src.services.governance_service import get_governance_service
from src.services.inference_service import get_inference_service
from src.services.shap_service import get_shap_service


@st.cache_resource
def _load_ml_resources():
    """Load core ML inference and SHAP explainability models (heavy resources)."""
    return get_inference_service(), get_shap_service()


@st.cache_data
def load_governance_report() -> dict:
    """Load the persisted model governance report JSON safely."""
    try:
        return get_governance_service().load_report()
    except FileNotFoundError:
        report_path = Path("models/model_governance_report.json")
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}


def _get_session_agent_service(custom_key: str | None) -> AgentService:
    """
    Maintain a session-scoped AgentService isolated to this browser session.
    Rebuilds the instance whenever the session API key changes or is cleared,
    avoiding any mutation of os.environ.
    """
    normalized_key = custom_key.strip() if isinstance(custom_key, str) and custom_key.strip() else None
    sentinel = object()
    cached_agent = st.session_state.get("_session_agent_service")
    cached_key = st.session_state.get("_session_agent_key", sentinel)

    if cached_agent is None or cached_key is sentinel or cached_key != normalized_key:
        cached_agent = AgentService(api_key=normalized_key)
        st.session_state["_session_agent_service"] = cached_agent
        st.session_state["_session_agent_key"] = normalized_key

    return cached_agent


def load_services():
    """Load core ML inference, SHAP, and session-scoped Agent services."""
    inf_svc, shap_svc = _load_ml_resources()
    custom_key = st.session_state.get("custom_user_api_key")
    agent_svc = _get_session_agent_service(custom_key)
    return inf_svc, shap_svc, agent_svc


@st.cache_data
def load_personas():
    """Load benchmark personas for quick evaluation."""
    persona_file = Path("tests/benchmark_personas.json")
    if persona_file.exists():
        with open(persona_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _clear_drilldown_profile():
    """Clear batch drill-down state when user switches sidebar persona."""
    st.session_state.pop("drilldown_profile", None)


def render_sidebar():
    """Render the standard sidebar navigation and configuration widgets."""
    inf_svc, _, agent_svc = load_services()
    personas_data = load_personas()
    report = load_governance_report()

    optimal_threshold = float(inf_svc.optimal_threshold)
    slider_default = round(min(0.90, max(0.10, optimal_threshold)), 2)
    holdout_auc = float(
        report.get("metrics", {}).get("test_auc", inf_svc.metadata.get("test_auc", 0.0))
    )
    econ = inf_svc.economics_config
    meta = report.get("metadata", {})
    model_version = meta.get("model_version", inf_svc.metadata.get("model_version", "v2.2"))
    algorithm = meta.get("algorithm", inf_svc.metadata.get("algorithm", "LightGBM Classifier"))

    # Initialize persisted decision threshold once from model's optimal threshold
    if "custom_threshold" not in st.session_state:
        st.session_state["custom_threshold"] = slider_default
    else:
        st.session_state["custom_threshold"] = round(
            min(0.90, max(0.10, float(st.session_state["custom_threshold"]))), 2
        )

    with st.sidebar:
        st.title("📡 Telco Copilot")
        st.caption("Intelligent Customer Retention Platform")
        st.divider()

        st.subheader("⚙️ Status Sistem ML")
        # API Connection Badge
        client_test = agent_svc._get_client()
        if client_test is not None:
            if getattr(agent_svc, "api_provider", "") == "gemini":
                st.success("🟢 Google Gemini Agent Online")
            else:
                st.success("🟢 OpenRouter Agent Online")
        else:
            st.warning("🟡 Heuristic Fallback Active")

        # LLM Key Configuration expander
        with st.expander("🔑 Konfigurasi API Key LLM", expanded=(client_test is None)):
            if client_test is not None:
                active_model = agent_svc.model_ladder[0] if agent_svc.model_ladder else "-"
                st.caption(
                    f"Provider aktif: **{agent_svc.api_provider.upper()}** "
                    f"(`{active_model}`)"
                )
            else:
                st.caption(
                    "API Key belum terdeteksi di server/secrets. "
                    "Anda dapat memasukkan API Key di bawah untuk mengaktifkan AI Retensi:"
                )

            current_session_key = st.session_state.get("custom_user_api_key", "")
            user_input_key = st.text_input(
                "Gemini / OpenRouter API Key:",
                value=current_session_key,
                type="password",
                key="ui_key_input",
                placeholder="AQ... / AIza... / sk-or-...",
                help="Key disimpan secara aman hanya di memori sesi browser Anda.",
            )

            col_btn1, col_btn2 = st.columns([1, 1])
            with col_btn1:
                if st.button("Aktifkan AI", use_container_width=True, type="primary"):
                    cleaned = user_input_key.strip()
                    if cleaned:
                        st.session_state["custom_user_api_key"] = cleaned
                        st.session_state.pop("_session_agent_service", None)
                        st.session_state.pop("_session_agent_key", None)
                        st.rerun()
            with col_btn2:
                if st.button("Reset Key", use_container_width=True):
                    st.session_state.pop("custom_user_api_key", None)
                    st.session_state.pop("ui_key_input", None)
                    st.session_state.pop("_session_agent_service", None)
                    st.session_state.pop("_session_agent_key", None)
                    st.rerun()

            if client_test is None:
                st.markdown(
                    """
                    ---
                    💡 **Untuk Admin (Streamlit Cloud):**
                    Buka dashboard di [share.streamlit.io](https://share.streamlit.io) > **App Settings > Secrets**, tambahkan:
                    ```toml
                    GEMINI_API_KEY = "kunci_api_anda"
                    ```
                    Lalu save untuk mengaktifkan AI permanen tanpa input manual.
                    """
                )

        st.divider()

        st.subheader("🎯 Quick Preset Persona")
        persona_options = ["Custom Input"] + [
            f"{p['persona_id']}: {p['persona_name']}" for p in personas_data
        ]

        default_index = 1 if personas_data else 0

        selected_persona = st.selectbox(
            "Pilih Persona Evaluasi:",
            persona_options,
            index=default_index,
            key="selected_persona_name",
            on_change=_clear_drilldown_profile,
        )

        st.caption(f"Pagu Anggaran Maksimal: **${econ.max_incentive_budget_usd:.2f} / pelanggan**")

        st.divider()

        with st.expander("⚙️ Parameter Teknis & Governance ML", expanded=False):
            st.markdown(f"**Core Model:** {algorithm} ({model_version})")
            st.markdown(f"**Holdout ROC-AUC:** `{holdout_auc:.4f}`")
            st.markdown(f"**Ambang Finansial Optimal:** $\\tau^* = {optimal_threshold:.2f}$")
            st.markdown(f"**Margin Rate:** `{econ.gross_margin_rate * 100:.0f}%`")
            st.markdown(f"**Acceptance Rate:** `{econ.acceptance_rate * 100:.0f}%`")
            custom_threshold = st.slider(
                "Decision Threshold (Tau)",
                min_value=0.10,
                max_value=0.90,
                step=0.01,
                key="custom_threshold",
                help=(
                    "Probabilitas di atas ambang ini memicu aksi retensi (INTERVENE). "
                    f"Nilai optimal finansial global = {optimal_threshold:.2f}."
                ),
            )

    # Match selected profile if persona chosen
    preset_profile = None
    if selected_persona != "Custom Input":
        selected_id = selected_persona.split(":")[0]
        matched = [p for p in personas_data if p["persona_id"] == selected_id]
        if matched:
            preset_profile = matched[0]["profile"]

    return custom_threshold, preset_profile, selected_persona


def humanize_feature_name(raw_name: str) -> str:
    """Translates parent feature names and legacy encoded names into clean Indonesian labels."""
    name = raw_name.split("__")[-1].strip()

    # Aggregated parent feature mapping (all 23 model features)
    parent_mapping = {
        "Contract": "Jenis Kontrak",
        "tenure": "Masa Langganan (Tenure)",
        "TenureGroup": "Kelompok Masa Langganan",
        "MonthlyCharges": "Tagihan Bulanan",
        "TotalCharges": "Total Pengeluaran",
        "AverageMonthlyCost": "Rata-rata Biaya Bulanan",
        "MonthlyChargesRatio": "Rasio Biaya Bulanan",
        "TotalServices": "Total Layanan Aktif",
        "InternetService": "Layanan Internet",
        "OnlineSecurity": "Keamanan Online (Online Security)",
        "OnlineBackup": "Cadangan Online (Online Backup)",
        "DeviceProtection": "Proteksi Perangkat",
        "TechSupport": "Dukungan Teknis (Tech Support)",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming Movies",
        "PhoneService": "Layanan Telepon",
        "MultipleLines": "Saluran Telepon Ganda",
        "PaymentMethod": "Metode Pembayaran",
        "PaperlessBilling": "Tagihan Digital (Paperless)",
        "SeniorCitizen": "Warga Senior (≥65 thn)",
        "Partner": "Status Pasangan",
        "Dependents": "Tanggungan Keluarga",
        "gender": "Jenis Kelamin",
    }
    if name in parent_mapping:
        return parent_mapping[name]

    # Backward-compatible fallback for legacy OHE feature names
    legacy_ohe_mapping = {
        "Contract_Month-to-month": "Kontrak Bulanan",
        "Contract_One year": "Kontrak 1 Tahun",
        "Contract_Two year": "Kontrak 2 Tahun",
        "OnlineSecurity_No": "Tanpa Online Security",
        "OnlineSecurity_Yes": "Online Security Aktif",
        "OnlineSecurity_No internet service": "Tanpa Layanan Internet",
        "TechSupport_No": "Tanpa Tech Support",
        "TechSupport_Yes": "Tech Support Aktif",
        "TechSupport_No internet service": "Tanpa Layanan Internet",
        "InternetService_Fiber optic": "Internet Fiber Optic",
        "InternetService_DSL": "Internet DSL",
        "InternetService_No": "Tanpa Layanan Internet",
        "PaymentMethod_Electronic check": "Bayar via Electronic Check",
        "PaymentMethod_Mailed check": "Bayar via Mailed Check",
        "PaymentMethod_Bank transfer (automatic)": "Transfer Bank Otomatis",
        "PaymentMethod_Credit card (automatic)": "Kartu Kredit Otomatis",
        "PaperlessBilling_Yes": "Tagihan Digital (Paperless)",
        "PaperlessBilling_No": "Tagihan Manual (Kertas)",
        "MultipleLines_Yes": "Multiple Lines Aktif",
        "MultipleLines_No": "Tanpa Multiple Lines",
        "MultipleLines_No phone service": "Tanpa Saluran Telepon",
        "OnlineBackup_No": "Tanpa Online Backup",
        "OnlineBackup_Yes": "Online Backup Aktif",
        "OnlineBackup_No internet service": "Tanpa Layanan Internet",
        "DeviceProtection_No": "Tanpa Proteksi Perangkat",
        "DeviceProtection_Yes": "Proteksi Perangkat Aktif",
        "DeviceProtection_No internet service": "Tanpa Layanan Internet",
        "StreamingTV_Yes": "Streaming TV Aktif",
        "StreamingTV_No": "Tanpa Streaming TV",
        "StreamingTV_No internet service": "Tanpa Layanan Internet",
        "StreamingMovies_Yes": "Streaming Movies Aktif",
        "StreamingMovies_No": "Tanpa Streaming Movies",
        "StreamingMovies_No internet service": "Tanpa Layanan Internet",
        "SeniorCitizen_0": "Bukan Lansia (<65 thn)",
        "SeniorCitizen_1": "Warga Senior (Lansia)",
        "Partner_No": "Belum Berkeluarga",
        "Partner_Yes": "Memiliki Pasangan",
        "Dependents_No": "Tanpa Tanggungan",
        "Dependents_Yes": "Memiliki Tanggungan",
        "PhoneService_Yes": "Layanan Telepon Aktif",
        "PhoneService_No": "Tanpa Layanan Telepon",
        "gender_Male": "Jenis Kelamin: Laki-laki",
        "gender_Female": "Jenis Kelamin: Perempuan",
    }
    return legacy_ohe_mapping.get(name, name.replace("_", " "))
