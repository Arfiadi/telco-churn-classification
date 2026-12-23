"""Page 1: Single Customer Risk Profiler & Retention Copilot."""

from datetime import datetime, timezone
import hashlib
import html
import re
import plotly.graph_objects as go
import streamlit as st

from src.services.agent_service import mask_customer_id
from src.services.agent_tools import (
    calculate_retention_roi,
    simulate_churn_impact,
)
from src.services.schemas import CustomerDiagnostic, CustomerProfile, InferenceResult, RetentionPlan
from src.ui.common import humanize_feature_name, load_services, render_sidebar
from src.ui.components import (
    render_badge_card,
    render_decision_card,
    render_factor_card,
    render_metric_card,
    render_risk_gauge,
)
from src.ui.styles import apply_custom_css

# Apply custom styling
apply_custom_css()

# Render shared sidebar & load services
custom_threshold, preset_profile, selected_persona_name = render_sidebar()
inf_svc, shap_svc, _ = load_services()
econ = inf_svc.economics_config

st.subheader("🔍 Profil Risiko Pelanggan & Rekomendasi Tindakan")

# Resolve active default profile: batch drill-down takes precedence until cleared or persona switches
drilldown_profile = st.session_state.get("drilldown_profile")
if drilldown_profile:
    active_default_profile = drilldown_profile
    profile_scope = f"drill_{hashlib.sha256(str(drilldown_profile.get('customer_id', 'unknown')).encode('utf-8')).hexdigest()[:8]}"
    dd_col1, dd_col2 = st.columns([3, 1])
    with dd_col1:
        st.info(
            f"🔎 Menampilkan profil drill-down dari **Batch Work Queue**: "
            f"`{drilldown_profile.get('customer_id', 'CUST-UNKNOWN')}`"
        )
    with dd_col2:
        if st.button(
            "Kembali ke preset/input normal",
            key="btn_clear_drilldown",
            use_container_width=True,
        ):
            st.session_state.pop("drilldown_profile", None)
            st.rerun()
else:
    active_default_profile = preset_profile
    profile_scope = f"preset_{hashlib.sha256(selected_persona_name.encode('utf-8')).hexdigest()[:8]}"


def get_val(key: str, default):
    if active_default_profile and key in active_default_profile:
        return active_default_profile[key]
    return default


def _safe_index(options: list[str], value, fallback: str) -> int:
    if value in options:
        return options.index(value)
    return options.index(fallback)


is_form_expanded = selected_persona_name == "Custom Input" and drilldown_profile is None

with st.expander("📝 Form Parameter Pelanggan (19 Fitur)", expanded=is_form_expanded):
    st.caption(
        "💡 Form terbagi ke dalam 3 kelompok logis dengan sinkronisasi otomatis dependensi layanan. "
        "Anda juga dapat memilih Quick Preset persona di sidebar."
    )

    subtab_demo, subtab_serv, subtab_fin = st.tabs([
        "👤 Demografi & Kontrak",
        "🌐 Portofolio Layanan & Add-ons",
        "💳 Finansial & Pembayaran",
    ])

    with subtab_demo:
        d1_1, d1_2, d1_3 = st.columns(3)
        with d1_1:
            customer_id = st.text_input(
                "ID Pelanggan",
                value=str(get_val("customer_id", "CUST-1001")),
                key=f"{profile_scope}_customer_id",
            )
        with d1_2:
            gender_opts = ["Male", "Female"]
            gender = st.selectbox(
                "Jenis Kelamin",
                gender_opts,
                index=_safe_index(gender_opts, get_val("gender", "Male"), "Male"),
                key=f"{profile_scope}_gender",
            )
        with d1_3:
            senior_opts = ["Tidak", "Ya"]
            senior_default = 1 if int(get_val("SeniorCitizen", 0)) == 1 else 0
            senior_label = st.selectbox(
                "Warga Senior (≥65 thn)",
                senior_opts,
                index=senior_default,
                key=f"{profile_scope}_senior",
            )
            senior = 1 if senior_label == "Ya" else 0

        d2_1, d2_2, d2_3 = st.columns(3)
        with d2_1:
            yn_opts = ["Yes", "No"]
            partner = st.selectbox(
                "Status Pasangan",
                yn_opts,
                index=_safe_index(yn_opts, get_val("Partner", "No"), "No"),
                key=f"{profile_scope}_partner",
            )
        with d2_2:
            dependents = st.selectbox(
                "Tanggungan",
                yn_opts,
                index=_safe_index(yn_opts, get_val("Dependents", "No"), "No"),
                key=f"{profile_scope}_dependents",
            )
        with d2_3:
            contract_opts = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox(
                "Jenis Kontrak",
                contract_opts,
                index=_safe_index(contract_opts, get_val("Contract", "Month-to-month"), "Month-to-month"),
                key=f"{profile_scope}_contract",
            )

        d3_1, _, _ = st.columns(3)
        with d3_1:
            tenure_default = max(0, min(100, int(get_val("tenure", 4))))
            tenure = st.number_input(
                "Masa Langganan (Bulan)",
                min_value=0,
                max_value=100,
                value=tenure_default,
                key=f"{profile_scope}_tenure",
            )

    with subtab_serv:
        c2_1, c2_2, c2_3 = st.columns(3)
        with c2_1:
            phone_opts = ["Yes", "No"]
            phone_service = st.selectbox(
                "Phone Service",
                phone_opts,
                index=_safe_index(phone_opts, get_val("PhoneService", "Yes"), "Yes"),
                key=f"{profile_scope}_phone",
            )
            if phone_service == "No":
                mult_lines = st.selectbox(
                    "Multiple Lines",
                    ["No phone service"],
                    index=0,
                    disabled=True,
                    key=f"{profile_scope}_ml_off",
                    help="Otomatis diset ke 'No phone service' saat Phone Service = 'No'.",
                )
            else:
                ml_opts = ["No", "Yes"]
                ml_default = get_val("MultipleLines", "No")
                if ml_default == "No phone service":
                    ml_default = "No"
                mult_lines = st.selectbox(
                    "Multiple Lines",
                    ml_opts,
                    index=_safe_index(ml_opts, ml_default, "No"),
                    key=f"{profile_scope}_ml_on",
                )

            internet_opts = ["Fiber optic", "DSL", "No"]
            internet = st.selectbox(
                "Internet Service",
                internet_opts,
                index=_safe_index(internet_opts, get_val("InternetService", "Fiber optic"), "Fiber optic"),
                key=f"{profile_scope}_internet",
            )

        def _render_internet_addon(label: str, field_name: str, suffix: str) -> str:
            if internet == "No":
                return st.selectbox(
                    label,
                    ["No internet service"],
                    index=0,
                    disabled=True,
                    key=f"{profile_scope}_{suffix}_off",
                    help="Otomatis diset ke 'No internet service' saat Internet Service = 'No'.",
                )
            addon_opts = ["No", "Yes"]
            default_val = get_val(field_name, "No")
            if default_val == "No internet service":
                default_val = "No"
            return st.selectbox(
                label,
                addon_opts,
                index=_safe_index(addon_opts, default_val, "No"),
                key=f"{profile_scope}_{suffix}_on",
            )

        with c2_2:
            sec = _render_internet_addon("Online Security", "OnlineSecurity", "sec")
            backup = _render_internet_addon("Online Backup", "OnlineBackup", "backup")
            device = _render_internet_addon("Device Protection", "DeviceProtection", "device")
        with c2_3:
            tech = _render_internet_addon("Tech Support", "TechSupport", "tech")
            tv = _render_internet_addon("Streaming TV", "StreamingTV", "tv")
            movies = _render_internet_addon("Streaming Movies", "StreamingMovies", "movies")

    with subtab_fin:
        c3_1, c3_2 = st.columns(2)
        with c3_1:
            billing_opts = ["Yes", "No"]
            billing = st.selectbox(
                "Paperless Billing",
                billing_opts,
                index=_safe_index(billing_opts, get_val("PaperlessBilling", "Yes"), "Yes"),
                key=f"{profile_scope}_billing",
            )
            pay_opts = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            payment = st.selectbox(
                "Payment Method",
                pay_opts,
                index=_safe_index(pay_opts, get_val("PaymentMethod", "Electronic check"), "Electronic check"),
                key=f"{profile_scope}_payment",
            )
        with c3_2:
            monthly_default = max(10.0, min(200.0, float(get_val("MonthlyCharges", 85.0))))
            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=10.0,
                max_value=200.0,
                value=monthly_default,
                step=0.5,
                key=f"{profile_scope}_monthly",
            )
            raw_total = get_val("TotalCharges", monthly * max(tenure, 1))
            total_default = max(0.0, min(10000.0, float(raw_total if raw_total is not None else 0.0)))
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=total_default,
                step=10.0,
                key=f"{profile_scope}_total",
            )

# Build validated CustomerProfile
current_profile = CustomerProfile(
    customer_id=customer_id,
    gender=gender,
    SeniorCitizen=senior,
    Partner=partner,
    Dependents=dependents,
    tenure=tenure,
    PhoneService=phone_service,
    MultipleLines=mult_lines,
    InternetService=internet,
    OnlineSecurity=sec,
    OnlineBackup=backup,
    DeviceProtection=device,
    TechSupport=tech,
    StreamingTV=tv,
    StreamingMovies=movies,
    Contract=contract,
    PaperlessBilling=billing,
    PaymentMethod=payment,
    MonthlyCharges=monthly,
    TotalCharges=total,
)

# Execute ML Inference & SHAP explanation
inf_result = inf_svc.predict_single(current_profile, custom_threshold=custom_threshold)
diagnostic = shap_svc.explain_customer(current_profile, top_k=3)

# Top KPI Metrics & Risk Indicator Display
st.markdown("### 📊 Status Risiko Pelanggan & Dampak Finansial")
k1, k2, k3, k4 = st.columns(4)

with k1:
    render_risk_gauge(inf_result.churn_probability, threshold=custom_threshold)
with k2:
    render_badge_card(
        "🛡️ Tingkat Risiko",
        inf_result.risk_level,
        f"Ambang Aktif: {custom_threshold * 100:.0f}% (Optimal: {inf_svc.optimal_threshold * 100:.0f}%)",
    )
with k3:
    decision_sub = (
        "Tindakan Retensi Diperlukan"
        if inf_result.decision == "INTERVENE"
        else "Akun Terjaga Stabil"
    )
    render_decision_card(
        "🎯 Status Rekomendasi",
        inf_result.decision,
        decision_sub,
        is_intervene=(inf_result.decision == "INTERVENE"),
    )
with k4:
    render_metric_card(
        "💰 Potensi Rugi Margin / Thn",
        f"${inf_result.expected_loss:,.2f}",
        (
            f"Margin CLV: ${inf_result.margin_clv:,.0f} ({econ.gross_margin_rate * 100:.0f}%) "
            f"| Break-Even: {inf_result.customer_break_even_threshold * 100:.1f}%"
        ),
        color_class="metric-value-warning",
    )

# Explainable AI & Factor Attribution Visualization
st.divider()
st.markdown("### 🔍 Analisis Faktor Pemicu & Penahan Churn")
st.caption(
    "Kontribusi SHAP teragregasi per fitur induk (unscaled value) terhadap log-odds margin model "
    "yang memengaruhi kecenderungan retensi vs risiko akun."
)

col_shap_plot, col_shap_desc = st.columns([1.35, 1.0])

with col_shap_plot:
    all_factors = diagnostic.top_risk_drivers + diagnostic.top_retention_anchors
    if all_factors:
        sorted_factors = sorted(all_factors, key=lambda f: f.shap_value)
        axis_labels = [
            f"{humanize_feature_name(f.feature_name)} [{f.feature_value}]"
            for f in sorted_factors
        ]
        vals = [f.shap_value for f in sorted_factors]
        colors = ["#f87171" if v > 0 else "#34d399" for v in vals]
        explanations = [f.human_explanation for f in sorted_factors]
        types = ["Pemicu Risiko (+)" if v > 0 else "Penjaga Loyalitas (-)" for v in vals]
        raw_names = [f.feature_name for f in sorted_factors]
        labels = [f"{v:+.3f}" for v in vals]

        fig_shap = go.Figure()
        fig_shap.add_trace(
            go.Bar(
                y=axis_labels,
                x=vals,
                text=labels,
                textposition="auto",
                textfont=dict(color="#f8fafc", size=10, family="monospace"),
                orientation="h",
                marker=dict(
                    color=colors,
                    line=dict(color="rgba(255, 255, 255, 0.25)", width=1),
                ),
                customdata=list(zip(types, explanations, raw_names)),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    + "Fitur Induk: <code>%{customdata[2]}</code><br>"
                    + "Kontribusi SHAP (Log-Odds): <b>%{x:+.4f}</b><br>"
                    + "Kategori: %{customdata[0]}<br>"
                    + "<i>%{customdata[1]}</i><extra></extra>"
                ),
            )
        )

        fig_shap.update_layout(
            title=dict(
                text="<b>Kontribusi Fitur Induk (Aggregated SHAP) terhadap Keputusan Pelanggan</b>",
                font=dict(size=13, color="#f8fafc", family="Plus Jakarta Sans"),
            ),
            xaxis=dict(
                title=dict(text="Tingkat Pengaruh (SHAP Value)", font=dict(color="#94a3b8", size=11)),
                tickfont=dict(color="#94a3b8", size=10),
                gridcolor="rgba(255, 255, 255, 0.08)",
                zerolinecolor="rgba(148, 163, 184, 0.5)",
                zerolinewidth=1.5,
            ),
            yaxis=dict(
                tickfont=dict(color="#f1f5f9", size=11),
                automargin=True,
            ),
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(0, 0, 0, 0)",
            margin=dict(l=10, r=25, t=35, b=25),
            height=430,
        )
        st.plotly_chart(
            fig_shap,
            width="stretch",
            alt="Grafik faktor SHAP teragregasi penentu risiko dan retensi pelanggan",
        )
    else:
        st.info("Tidak ada kontribusi SHAP non-nol yang signifikan untuk profil ini.")

with col_shap_desc:
    st.markdown("**🚨 Faktor Utama Pemicu Risiko:**")
    for rd in diagnostic.top_risk_drivers:
        feature_clean = html.escape(humanize_feature_name(rd.feature_name))
        val_badge = html.escape(str(rd.feature_value))
        explanation_safe = html.escape(rd.human_explanation)
        title_with_badge = (
            f"{feature_clean} "
            f"<span style='font-size:0.75rem; color:#e2e8f0; background:rgba(248,113,113,0.18); "
            f"padding:1px 6px; border-radius:4px; border:1px solid rgba(248,113,113,0.35);'>{val_badge}</span>"
        )
        render_factor_card(title_with_badge, rd.shap_value, explanation_safe, is_risk=True)

    if diagnostic.top_retention_anchors:
        st.markdown("**🛡️ Faktor Utama Penjaga Loyalitas:**")
        for ra in diagnostic.top_retention_anchors:
            feature_clean = html.escape(humanize_feature_name(ra.feature_name))
            val_badge = html.escape(str(ra.feature_value))
            explanation_safe = html.escape(ra.human_explanation)
            title_with_badge = (
                f"{feature_clean} "
                f"<span style='font-size:0.75rem; color:#e2e8f0; background:rgba(52,211,153,0.18); "
                f"padding:1px 6px; border-radius:4px; border:1px solid rgba(52,211,153,0.35);'>{val_badge}</span>"
            )
            render_factor_card(title_with_badge, ra.shap_value, explanation_safe, is_risk=False)


# -----------------------------------------------------
# WHAT-IF COUNTERFACTUAL SANDBOX (ISOLATED FRAGMENT)
# -----------------------------------------------------
st.divider()
st.markdown("### 🧪 Simulasi Intervensi Penawaran (What-If)")
st.caption(
    "Uji coba dampak modifikasi penawaran kontrak atau paket proteksi terhadap penurunan risiko secara instan."
)


@st.fragment
def render_whatif_sandbox(profile: CustomerProfile, baseline_monthly: float):
    has_internet = profile.InternetService != "No"
    w1, w2, w3 = st.columns(3)
    with w1:
        whatif_contract = st.selectbox(
            "Simulasi Kontrak:",
            ["Sama dengan Profil", "One year", "Two year", "Month-to-month"],
            key="whatif_contract",
        )
    with w2:
        if has_internet:
            whatif_tech = st.selectbox(
                "Simulasi Tech Support:",
                ["Sama dengan Profil", "Yes", "No"],
                key="whatif_tech",
            )
        else:
            st.selectbox(
                "Simulasi Tech Support:",
                ["Tidak tersedia (tanpa internet)"],
                index=0,
                disabled=True,
                key="whatif_tech_disabled",
            )
            whatif_tech = "Sama dengan Profil"
    with w3:
        if has_internet:
            whatif_security = st.selectbox(
                "Simulasi Online Security:",
                ["Sama dengan Profil", "Yes", "No"],
                key="whatif_security",
            )
        else:
            st.selectbox(
                "Simulasi Online Security:",
                ["Tidak tersedia (tanpa internet)"],
                index=0,
                disabled=True,
                key="whatif_security_disabled",
            )
            whatif_security = "Sama dengan Profil"

    if not has_internet:
        st.caption(
            "ℹ️ Opsi add-on Tech Support & Online Security dinonaktifkan karena pelanggan tidak berlangganan layanan internet."
        )

    mods = {}
    if whatif_contract != "Sama dengan Profil":
        mods["Contract"] = whatif_contract
    if has_internet and whatif_tech != "Sama dengan Profil":
        mods["TechSupport"] = whatif_tech
    if has_internet and whatif_security != "Sama dengan Profil":
        mods["OnlineSecurity"] = whatif_security

    if mods:
        # Realistic perk cost matching RETENTION_CATALOG, capped at company budget guardrail ($20)
        contract_upgrade = (
            "Contract" in mods
            and mods["Contract"] != profile.Contract
            and mods["Contract"] in ("One year", "Two year")
        )
        addon_upgrade = (
            ("TechSupport" in mods and mods["TechSupport"] == "Yes" and profile.TechSupport != "Yes")
            or ("OnlineSecurity" in mods and mods["OnlineSecurity"] == "Yes" and profile.OnlineSecurity != "Yes")
        )

        raw_perk_cost = 0.0
        if contract_upgrade:
            raw_perk_cost += 20.0
        if addon_upgrade:
            raw_perk_cost += 15.0

        bundle_capped = raw_perk_cost > econ.max_incentive_budget_usd
        estimated_cost = min(raw_perk_cost, float(econ.max_incentive_budget_usd))

        try:
            sim_out = simulate_churn_impact(profile, mods)
            net_eval = calculate_retention_roi(
                baseline_monthly,
                sim_out["baseline_churn_prob"],
                sim_out["simulated_churn_prob"],
                estimated_cost,
                config=econ,
            )
        except ValueError as exc:
            st.error(f"Simulasi tidak valid: {exc}")
            return

        sw1, sw2, sw3, sw4 = st.columns(4)
        sw1.metric(
            "Probabilitas Baru",
            f"{sim_out['simulated_churn_prob'] * 100:.1f}%",
            delta=f"-{sim_out['absolute_drop'] * 100:.1f}%",
            delta_color="inverse",
        )
        sw2.metric(
            "Penurunan Relatif",
            f"{sim_out['relative_drop_pct']:.1f}%",
            delta="Pengurangan Risiko",
        )
        sw3.metric(
            "Estimasi Biaya Paket",
            f"${estimated_cost:,.2f}",
            delta="Bundled Cap" if bundle_capped else f"Pagu ≤ ${econ.max_incentive_budget_usd:.0f}",
            delta_color="off",
        )
        sw4.metric(
            "Projected Net Value",
            f"${net_eval['projected_net_value_usd']:,.2f}",
            delta="Finansial Positif" if net_eval["is_profitable"] else "Net Non-profit",
        )

        if bundle_capped:
            st.caption(
                f"💡 Kombinasi kontrak + add-on (nilai katalog ${raw_perk_cost:.2f}) "
                f"dibatasi pada pagu bundel **${estimated_cost:.2f}** agar sesuai guardrail anggaran."
            )

        st.caption(
            f"⚠️ **Catatan Proxy Observasional:** Hasil What-If adalah estimasi *observational counterfactual proxy* "
            f"(telah memperhitungkan `gross_margin_rate={econ.gross_margin_rate * 100:.0f}%` dan "
            f"`acceptance_rate={econ.acceptance_rate * 100:.0f}%`), **bukan** jaminan uplift kausal eksperimen A/B."
        )
    else:
        st.info("💡 Ubah salah satu opsi simulasi di atas untuk mengevaluasi dampak intervensi terhadap penurunan risiko.")


render_whatif_sandbox(current_profile, monthly)


def _build_retention_brief_markdown(
    profile: CustomerProfile,
    inf_res: InferenceResult,
    diag: CustomerDiagnostic,
    plan: RetentionPlan,
) -> str:
    """Build a downloadable Markdown retention brief (FR-7)."""
    masked_id = mask_customer_id(profile.customer_id)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    risk_lines = [
        f"- **{humanize_feature_name(f.feature_name)}** (`{f.feature_name}` = `{f.feature_value}`): "
        f"`{f.shap_value:+.4f}` — {f.human_explanation}"
        for f in diag.top_risk_drivers
    ] or ["- Tidak ada pemicu risiko utama yang signifikan."]

    anchor_lines = [
        f"- **{humanize_feature_name(f.feature_name)}** (`{f.feature_name}` = `{f.feature_value}`): "
        f"`{f.shap_value:+.4f}` — {f.human_explanation}"
        for f in diag.top_retention_anchors
    ] or ["- Tidak ada jangkar loyalitas utama yang signifikan."]

    return "\n".join([
        "# Telco Retention Brief",
        "",
        f"- **Generated At:** {now_utc}",
        f"- **Customer ID (Display):** `{profile.customer_id or 'CUST-UNKNOWN'}`",
        f"- **Customer ID (Masked / PII-Safe):** `{masked_id}`",
        f"- **Generation Source:** `{plan.generation_source}`",
        "",
        "## 1. Ringkasan Profil Pelanggan",
        "| Atribut | Nilai |",
        "| --- | --- |",
        f"| Jenis Kelamin / Senior | {profile.gender} / {'Ya' if profile.SeniorCitizen == 1 else 'Tidak'} |",
        f"| Status Pasangan / Tanggungan | {profile.Partner} / {profile.Dependents} |",
        f"| Masa Langganan (Tenure) | {profile.tenure} bulan |",
        f"| Jenis Kontrak | {profile.Contract} |",
        f"| Layanan Internet | {profile.InternetService} |",
        f"| Phone / Multiple Lines | {profile.PhoneService} / {profile.MultipleLines} |",
        f"| Tech Support / Online Security | {profile.TechSupport} / {profile.OnlineSecurity} |",
        f"| Metode Pembayaran | {profile.PaymentMethod} (Paperless: {profile.PaperlessBilling}) |",
        f"| Tagihan Bulanan / Total | ${profile.MonthlyCharges:,.2f} / ${profile.TotalCharges:,.2f} |",
        "",
        "## 2. Metrik Risiko & Unit Economics",
        "| Metrik | Nilai |",
        "| --- | --- |",
        f"| Probabilitas Risiko (Baseline) | {inf_res.churn_probability * 100:.2f}% |",
        f"| Ambang Keputusan Aktif (τ) | {inf_res.optimal_threshold:.2f} |",
        f"| Keputusan & Tingkat Risiko | {inf_res.decision} ({inf_res.risk_level}) |",
        f"| Margin CLV ({econ.horizon_months} bln, {econ.gross_margin_rate * 100:.0f}% margin) | ${inf_res.margin_clv:,.2f} |",
        f"| Margin-Adjusted Expected Loss | ${inf_res.expected_loss:,.2f} |",
        f"| Customer Break-Even Threshold | {inf_res.customer_break_even_threshold * 100:.2f}% |",
        "",
        "## 3. Faktor Utama SHAP (Aggregated Parent Features)",
        "### Pemicu Risiko",
        *risk_lines,
        "",
        "### Penjaga Loyalitas",
        *anchor_lines,
        "",
        "## 4. Rekomendasi Paket Retensi",
        f"- **Paket:** {plan.recommended_package_name}",
        f"- **Perk ID:** `{plan.selected_perk_id or 'N/A'}`",
        f"- **Confidence Level:** `{plan.confidence_level}`",
        f"- **Biaya Insentif:** ${plan.incentive_cost_usd:,.2f} (Pagu ≤ ${econ.max_incentive_budget_usd:.2f})",
        f"- **Probabilitas Simulasi Pasca Aksi:** {plan.simulated_churn_prob * 100:.2f}%",
        f"- **Penurunan Risiko Relatif:** {plan.risk_reduction_pct:.2f}%",
        f"- **Projected Net Value (USD):** ${plan.projected_net_value_usd:,.2f}",
        "",
        "**Diagnosis Akar Masalah:**",
        plan.root_cause_diagnosis,
        "",
        "> **Catatan Metodologis (Observational Counterfactual Proxy):** Proyeksi probabilitas "
        f"dan nilai bersih mengasumsikan `gross_margin_rate={econ.gross_margin_rate * 100:.0f}%` dan "
        f"`acceptance_rate={econ.acceptance_rate * 100:.0f}%` melalui simulasi model observasional, "
        "bukan jaminan efek kausal dari eksperimen A/B.",
        "",
        "## 5. Naskah Komunikasi (Outreach Script)",
        plan.outreach_script,
        "",
    ])


# -----------------------------------------------------
# AGENTIC RETENTION COPILOT (ISOLATED FRAGMENT)
# -----------------------------------------------------
st.divider()
st.markdown("### 🤖 Asisten Rekomendasi Tindakan Retensi (AI Copilot)")
st.write(
    f"Rekomendasi paket retensi otomatis dengan efisiensi biaya intervensi optimal "
    f"(pagu ≤ ${econ.max_incentive_budget_usd:.0f}), proyeksi penghematan (ROI), dan naskah komunikasi ramah pelanggan."
)


@st.fragment
def render_copilot_section(
    profile: CustomerProfile,
    diag: CustomerDiagnostic,
    inf_res: InferenceResult,
):
    sig_payload = f"{profile.model_dump_json()}|{diag.baseline_churn_prob:.4f}|{diag.decision_threshold:.4f}"
    plan_sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]

    if st.button("Buat rencana retensi strategis", icon=":material/bolt:", type="primary", key="btn_gen_plan"):
        with st.spinner("Mengorkestrasi Agen AI & Menghitung Optimasi Intervensi..."):
            _, _, active_agent = load_services()
            generated_plan = active_agent.generate_retention_plan(profile, diag)
        st.session_state["latest_retention_plan"] = generated_plan.model_dump()
        st.session_state["latest_retention_plan_sig"] = plan_sig

    stored_plan_data = st.session_state.get("latest_retention_plan")
    stored_plan_sig = st.session_state.get("latest_retention_plan_sig")

    if not stored_plan_data or stored_plan_sig != plan_sig:
        return

    try:
        plan = RetentionPlan(**stored_plan_data)
    except Exception:
        st.session_state.pop("latest_retention_plan", None)
        st.session_state.pop("latest_retention_plan_sig", None)
        return

    source_label = (
        "🤖 Google Gemini AI Copilot"
        if "GEMINI" in plan.generation_source
        else "🤖 OpenRouter AI Copilot"
        if ("OPENROUTER" in plan.generation_source or "PYDANTIC_AI" in plan.generation_source)
        else "🛡️ Offline Deterministic Heuristic Engine"
    )
    st.success(f"Strategi Retensi Siap Dieksekusi! (Sumber: {source_label})")

    p_col1, p_col2 = st.columns([1.2, 1.0])
    with p_col1:
        net_val = plan.projected_net_value_usd
        if net_val > 0.0:
            net_val_str = f"+${net_val:,.2f}"
            net_val_color = "#10b981"
            net_label = "ROI Positif"
            net_label_color = "#10b981"
        elif net_val == 0.0:
            net_val_str = "$0.00"
            net_val_color = "#38bdf8"
            net_label = "Apresiasi Loyalitas"
            net_label_color = "#38bdf8"
        else:
            net_val_str = f"-${abs(net_val):,.2f}"
            net_val_color = "#f87171"
            net_label = "Net Defisit / Non-profit"
            net_label_color = "#f87171"

        pkg_name_safe = html.escape(plan.recommended_package_name)
        diagnosis_safe = html.escape(plan.root_cause_diagnosis)
        conf_safe = html.escape(plan.confidence_level)

        st.markdown(
            f"""
            <div class="copilot-action-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <h4 style="color: #60a5fa; margin: 0; font-size: 1.2rem;">📋 {pkg_name_safe}</h4>
                    <span class="badge-pill badge-mod">Confidence: {conf_safe}</span>
                </div>
                <div style="background: rgba(15, 23, 42, 0.6); padding: 12px 14px; border-radius: 8px; margin-bottom: 14px; border: 1px solid rgba(51, 65, 85, 0.5);">
                    <strong style="color: #93c5fd; font-size: 0.85rem;">🔍 Diagnosis Akar Masalah:</strong>
                    <p style="margin: 4px 0 0 0; font-size: 0.9rem; color: #e2e8f0; line-height: 1.5;">{diagnosis_safe}</p>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-top: 14px;">
                    <div style="background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 8px;">
                        <span style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;">Biaya Insentif</span><br>
                        <span style="font-size: 1.35rem; font-weight: 800; color: #10b981;">${plan.incentive_cost_usd:.2f}</span><br>
                        <small style="color: #64748b;">(Pagu &le; ${econ.max_incentive_budget_usd:.0f})</small>
                    </div>
                    <div style="background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 8px;">
                        <span style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;">Prediksi Pasca Aksi</span><br>
                        <span style="font-size: 1.35rem; font-weight: 800; color: #38bdf8;">{plan.simulated_churn_prob * 100:.1f}%</span><br>
                        <small style="color: #10b981;">(-{plan.risk_reduction_pct:.1f}%)</small>
                    </div>
                    <div style="background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 8px;">
                        <span style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;">Saved Net Value</span><br>
                        <span style="font-size: 1.35rem; font-weight: 800; color: {net_val_color};">{net_val_str}</span><br>
                        <small style="color: {net_label_color}; font-weight: 600;">{net_label}</small>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if plan.is_observational_proxy:
            st.caption(
                "⚠️ Proyeksi nilai bersih di atas menggunakan simulasi *observational counterfactual proxy* "
                "(bukan hasil eksperimen A/B kausal)."
            )

    with p_col2:
        script_safe = html.escape(plan.outreach_script)
        st.markdown(
            """
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="color: #f1f5f9; font-size: 0.95rem;">📞 Naskah Outreach Customer Success:</strong>
                <span style="font-size: 0.75rem; color: #38bdf8; background: rgba(56, 189, 248, 0.15); padding: 2px 8px; border-radius: 4px; border: 1px solid rgba(56, 189, 248, 0.3);">💬 Personalized Empathy Script</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="copilot-script-bubble" style="margin-bottom: 10px;">
                <p style="margin: 0; line-height: 1.6; font-size: 0.92rem; color: #f8fafc;">{script_safe}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("📋 Salin Naskah (Format Teks)", expanded=False):
            st.code(plan.outreach_script, language=None, wrap_lines=True)

        # FR-7: Export Retention Brief (.md)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", profile.customer_id or "customer")
        brief_md = _build_retention_brief_markdown(profile, inf_res, diag, plan)
        st.download_button(
            label="Export Retention Brief (.md)",
            data=brief_md.encode("utf-8"),
            file_name=f"retention_brief_{safe_id}.md",
            mime="text/markdown",
            icon=":material/download:",
            key="btn_export_brief",
            use_container_width=True,
            help="Unduh ringkasan analisis risiko, SHAP, simulasi paket, dan naskah outreach dalam format Markdown.",
        )


render_copilot_section(current_profile, diagnostic, inf_result)
