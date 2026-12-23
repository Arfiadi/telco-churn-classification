"""Page 3: Executive Governance & Model Diagnostics."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.services.governance_service import get_governance_service
from src.ui.common import humanize_feature_name, load_governance_report, render_sidebar
from src.ui.components import render_metric_card
from src.ui.styles import apply_custom_css

# Apply custom styling
apply_custom_css()

# Render shared sidebar & capture active threshold
custom_threshold, _, _ = render_sidebar()

st.subheader("📈 Executive Governance, Performance & Cost-Benefit Calibration")
st.caption(
    "Audit komprehensif performa model Machine Learning, kalibrasi probabilitas, "
    "estimasi keuntungan unit economics aktual dari laporan governance, dan monitoring drift PSI."
)

report = load_governance_report()
if not report:
    st.error(
        "File `models/model_governance_report.json` tidak ditemukan atau kosong. "
        "Jalankan `uv run python -m src.train` terlebih dahulu."
    )
    st.stop()

gov_svc = get_governance_service()
meta = report.get("metadata", {})
metrics = report.get("metrics", {})
econ = report.get("economics_config", {})
policies = report.get("policies", {})
cal_audit = report.get("calibration_audit", {})

opt_policy = policies.get("optimal_global", {})
def_policy = policies.get("default_050", {})
ev_policy = policies.get("customer_specific_ev", {})
opt_tau = float(meta.get("optimal_threshold", opt_policy.get("threshold", 0.50)))
n_test = int(meta.get("n_test", 0))
cal_method = str(meta.get("calibration_method", cal_audit.get("selected_method", "none")))

active_holdout = gov_svc.get_metrics_at_threshold(custom_threshold, source="holdout")
delta_profit_vs_def = active_holdout["delta_profit_vs_default"]
delta_recall_pct = active_holdout["delta_recall_vs_default"] * 100.0

# ------------------------------------------------------------------
# KPI ROW 1: Financial Impact (Active Threshold vs 0.50 & EV Policy)
# ------------------------------------------------------------------
st.markdown("#### 💰 Dampak Finansial & Efisiensi Retensi (Holdout Evaluation)")
eg1, eg2, eg3, eg4 = st.columns(4)
with eg1:
    profit_sign = "+" if delta_profit_vs_def >= 0 else "-"
    render_metric_card(
        f"💵 Net Profit @ τ={active_holdout['threshold']:.2f}",
        f"${active_holdout['net_profit']:,.2f}",
        f"{profit_sign}${abs(delta_profit_vs_def):,.2f} vs τ=0.50 | ROI {active_holdout['roi_multiple']:.2f}x",
        color_class="metric-value-warning",
    )
with eg2:
    render_metric_card(
        "⚡ Churn Capture Rate (Recall)",
        f"{active_holdout['recall'] * 100:.1f}%",
        f"{delta_recall_pct:+.1f}% vs τ=0.50 | Precision {active_holdout['precision'] * 100:.1f}%",
        color_class="metric-value-success",
    )
with eg3:
    render_metric_card(
        "🎯 Optimal Global τ* vs Aktif",
        f"τ* = {opt_tau:.2f}",
        f"Aktif: {custom_threshold:.2f} | Intervensi: {active_holdout['intervened_count']:,}/{n_test:,}",
        color_class="metric-value-info",
    )
with eg4:
    render_metric_card(
        "🧠 Customer-Specific EV Profit",
        f"${ev_policy.get('net_profit', 0.0):,.2f}",
        f"Mean τᵢ: {ev_policy.get('mean_threshold', 0.0):.4f} | ROI {ev_policy.get('roi_multiple', 0.0):.2f}x",
        color_class="metric-value-success",
    )

# ------------------------------------------------------------------
# KPI ROW 2: Model Health & Calibration Diagnostics
# ------------------------------------------------------------------
st.markdown("#### 🔬 Monitoring Kesehatan & Kalibrasi Model (Holdout)")
mg1, mg2, mg3, mg4 = st.columns(4)
with mg1:
    render_metric_card(
        "🎯 Holdout ROC-AUC",
        f"{metrics.get('test_auc', 0.0):.4f}",
        f"CV AUC: {metrics.get('cv_auc', 0.0):.4f} | {meta.get('model_version', 'v2.2')} ({meta.get('feature_set', 'full')})",
        color_class="metric-value-info",
    )
with mg2:
    render_metric_card(
        "📊 Holdout PR-AUC",
        f"{metrics.get('pr_auc', 0.0):.4f}",
        f"F1 Optimal: {metrics.get('f1_optimal', 0.0):.4f} | n_test={n_test:,}",
        color_class="metric-value-success",
    )
with mg3:
    render_metric_card(
        "🧮 Brier Score (Calibrated)",
        f"{metrics.get('brier_score', 0.0):.5f}",
        f"Raw: {metrics.get('raw_brier_score', 0.0):.5f} | Metode: {cal_method}",
        color_class="metric-value-info",
    )
with mg4:
    render_metric_card(
        "📐 ECE (10 Bins)",
        f"{metrics.get('ece', 0.0):.5f}",
        f"Log-Loss: {metrics.get('log_loss', 0.0):.4f} | Kalibrasi: {cal_method}",
        color_class="metric-value-success",
    )

st.divider()

# ------------------------------------------------------------------
# CHART 1: Real Threshold Tradeoff Curve (Holdout vs OOF)
# ------------------------------------------------------------------
st.markdown("### ⚖️ Kurva Tradeoff Finansial Aktual (Threshold Calibration)")
st.caption(
    "Data riil dari `models/model_governance_report.json`. "
    "Bandingkan Net Profit ($) dan Churn Recall (%) di setiap titik ambang keputusan."
)

curve_label = st.radio(
    "Sumber Kurva Evaluasi:",
    ["Holdout Test", "Out-of-Fold CV (OOF)"],
    horizontal=True,
    key="gov_curve_source",
)
curve_key = "holdout" if curve_label == "Holdout Test" else "oof"
curve = report.get("threshold_curves", {}).get(curve_key, {})

if curve and curve.get("thresholds"):
    thresholds = curve["thresholds"]
    profits = curve["net_profit"]
    recalls_pct = [r * 100.0 for r in curve["recall"]]

    fig_gov = go.Figure()
    fig_gov.add_trace(
        go.Scatter(
            x=thresholds,
            y=profits,
            name="Net Profit ($)",
            line=dict(color="#38bdf8", width=3),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.08)",
            hovertemplate="Ambang τ: %{x:.2f}<br>Net Profit: <b>$%{y:,.2f}</b><extra></extra>",
        )
    )
    fig_gov.add_trace(
        go.Scatter(
            x=thresholds,
            y=recalls_pct,
            name="Churn Recall (%)",
            line=dict(color="#34d399", width=2.5, dash="dot"),
            yaxis="y2",
            hovertemplate="Ambang τ: %{x:.2f}<br>Recall: <b>%{y:.1f}%</b><extra></extra>",
        )
    )

    if abs(custom_threshold - opt_tau) < 0.01:
        fig_gov.add_vline(
            x=opt_tau,
            line_width=2,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Optimal & Aktif (τ = {opt_tau:.2f})",
            annotation_position="top right",
            annotation_font=dict(color="#f87171", size=11),
        )
    else:
        fig_gov.add_vline(
            x=opt_tau,
            line_width=2,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Optimal τ* = {opt_tau:.2f}",
            annotation_position="top left",
            annotation_font=dict(color="#f87171", size=11),
        )
        fig_gov.add_vline(
            x=custom_threshold,
            line_width=2,
            line_dash="dot",
            line_color="#fbbf24",
            annotation_text=f"Aktif τ = {custom_threshold:.2f}",
            annotation_position="top right",
            annotation_font=dict(color="#fbbf24", size=11),
        )

    fig_gov.update_layout(
        title=dict(
            text=f"Kurva Net Profit ($) vs Churn Recall (%) — {curve_label}",
            font=dict(size=14, color="#f8fafc", family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            title=dict(text="Ambang Keputusan Risiko (Decision Threshold τ)", font=dict(color="#94a3b8", size=11)),
            tickfont=dict(color="#94a3b8"),
            gridcolor="rgba(51, 65, 85, 0.3)",
        ),
        yaxis=dict(
            title=dict(text="Expected Net Profit ($)", font=dict(color="#38bdf8", size=11)),
            tickfont=dict(color="#38bdf8"),
            gridcolor="rgba(51, 65, 85, 0.3)",
        ),
        yaxis2=dict(
            title=dict(text="Churn Recall (%)", font=dict(color="#34d399", size=11)),
            tickfont=dict(color="#34d399"),
            overlaying="y",
            side="right",
            range=[0, 105],
            gridcolor="rgba(0, 0, 0, 0)",
        ),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        legend=dict(
            x=0.02,
            y=0.02,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="rgba(51, 65, 85, 0.5)",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=10),
        ),
        margin=dict(l=40, r=40, t=55, b=40),
        height=390,
    )
    st.plotly_chart(
        fig_gov,
        width="stretch",
        alt=f"Kurva tradeoff finansial aktual Net Profit vs Churn Recall pada {curve_label}",
    )

with st.expander("📋 Ringkasan Perbandingan Kebijakan Threshold (Holdout)", expanded=False):
    policy_rows = [
        {
            "Kebijakan": "Default (τ = 0.50)",
            "Threshold": f"{def_policy.get('threshold', 0.50):.2f}",
            "Intervensi": def_policy.get("intervened_count", 0),
            "Biaya ($)": f"${def_policy.get('total_cost', 0.0):,.2f}",
            "Saved Margin ($)": f"${def_policy.get('total_saved_margin', 0.0):,.2f}",
            "Net Profit ($)": f"${def_policy.get('net_profit', 0.0):,.2f}",
            "ROI": f"{def_policy.get('roi_multiple', 0.0):.2f}x",
            "Recall": f"{def_policy.get('recall', 0.0) * 100:.1f}%",
            "Precision": f"{def_policy.get('precision', 0.0) * 100:.1f}%",
        },
        {
            "Kebijakan": f"Optimal Global (τ* = {opt_tau:.2f})",
            "Threshold": f"{opt_policy.get('threshold', opt_tau):.2f}",
            "Intervensi": opt_policy.get("intervened_count", 0),
            "Biaya ($)": f"${opt_policy.get('total_cost', 0.0):,.2f}",
            "Saved Margin ($)": f"${opt_policy.get('total_saved_margin', 0.0):,.2f}",
            "Net Profit ($)": f"${opt_policy.get('net_profit', 0.0):,.2f}",
            "ROI": f"{opt_policy.get('roi_multiple', 0.0):.2f}x",
            "Recall": f"{opt_policy.get('recall', 0.0) * 100:.1f}%",
            "Precision": f"{opt_policy.get('precision', 0.0) * 100:.1f}%",
        },
        {
            "Kebijakan": "Customer-Specific EV",
            "Threshold": f"Mean {ev_policy.get('mean_threshold', 0.0):.4f}",
            "Intervensi": ev_policy.get("intervened_count", 0),
            "Biaya ($)": f"${ev_policy.get('total_cost', 0.0):,.2f}",
            "Saved Margin ($)": f"${ev_policy.get('total_saved_margin', 0.0):,.2f}",
            "Net Profit ($)": f"${ev_policy.get('net_profit', 0.0):,.2f}",
            "ROI": f"{ev_policy.get('roi_multiple', 0.0):.2f}x",
            "Recall": f"{ev_policy.get('recall', 0.0) * 100:.1f}%",
            "Precision": f"{ev_policy.get('precision', 0.0) * 100:.1f}%",
        },
    ]
    st.dataframe(
        pd.DataFrame(policy_rows),
        width="stretch",
        hide_index=True,
        alt="Tabel perbandingan kebijakan threshold default, optimal global, dan customer-specific EV",
    )

# ------------------------------------------------------------------
# CHART 2: Reliability Diagram & ROC Curve (Side-by-Side)
# ------------------------------------------------------------------
st.divider()
st.markdown("### 📏 Diagnostik Kalibrasi & Diskriminasi Model")

col_rel, col_roc = st.columns(2)

with col_rel:
    rel = report.get("reliability_curve", {})
    prob_pred = rel.get("prob_pred", [])
    prob_true = rel.get("prob_true", [])
    counts = rel.get("count", [])
    if prob_pred and prob_true:
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                name="Kalibrasi Sempurna",
                mode="lines",
                line=dict(color="#64748b", width=1.5, dash="dash"),
            )
        )
        fig_rel.add_trace(
            go.Scatter(
                x=prob_pred,
                y=prob_true,
                name="Model Aktual",
                mode="lines+markers",
                line=dict(color="#38bdf8", width=2.5),
                marker=dict(size=8, color="#38bdf8", line=dict(color="#f8fafc", width=1)),
                customdata=counts if len(counts) == len(prob_pred) else None,
                hovertemplate=(
                    "Mean Predicted: %{x:.3f}<br>"
                    "Actual Rate: %{y:.3f}<br>"
                    "Bin Count: %{customdata}<extra></extra>"
                    if len(counts) == len(prob_pred)
                    else "Mean Predicted: %{x:.3f}<br>Actual Rate: %{y:.3f}<extra></extra>"
                ),
            )
        )
        fig_rel.update_layout(
            title=dict(
                text=f"Probability Calibration (Reliability Diagram, {rel.get('n_bins', 10)} Bins)",
                font=dict(size=13, color="#f8fafc", family="Plus Jakarta Sans"),
            ),
            xaxis=dict(
                title=dict(text="Mean Predicted Probability", font=dict(color="#94a3b8", size=11)),
                range=[0, 1],
                tickfont=dict(color="#94a3b8"),
                gridcolor="rgba(51, 65, 85, 0.3)",
            ),
            yaxis=dict(
                title=dict(text="Observed Positive Fraction", font=dict(color="#94a3b8", size=11)),
                range=[0, 1],
                tickfont=dict(color="#94a3b8"),
                gridcolor="rgba(51, 65, 85, 0.3)",
            ),
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(0, 0, 0, 0)",
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor="rgba(15, 23, 42, 0.8)",
                bordercolor="rgba(51, 65, 85, 0.5)",
                borderwidth=1,
                font=dict(color="#e2e8f0", size=10),
            ),
            margin=dict(l=40, r=20, t=45, b=40),
            height=360,
        )
        st.plotly_chart(
            fig_rel,
            width="stretch",
            alt="Diagram reliabilitas kalibrasi probabilitas model terhadap garis kalibrasi sempurna",
        )
    else:
        st.info("Data reliability curve tidak tersedia di laporan governance.")

with col_roc:
    roc = report.get("roc_curve", {})
    fpr = roc.get("fpr", [])
    tpr = roc.get("tpr", [])
    roc_auc = float(roc.get("auc", metrics.get("test_auc", 0.0)))
    if fpr and tpr:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                name="Random Baseline (0.50)",
                mode="lines",
                line=dict(color="#64748b", width=1.5, dash="dash"),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                name=f"Holdout ROC (AUC = {roc_auc:.4f})",
                mode="lines",
                line=dict(color="#34d399", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(52, 211, 153, 0.08)",
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
            )
        )
        fig_roc.update_layout(
            title=dict(
                text=f"ROC Curve Holdout (AUC = {roc_auc:.4f})",
                font=dict(size=13, color="#f8fafc", family="Plus Jakarta Sans"),
            ),
            xaxis=dict(
                title=dict(text="False Positive Rate (FPR)", font=dict(color="#94a3b8", size=11)),
                range=[0, 1],
                tickfont=dict(color="#94a3b8"),
                gridcolor="rgba(51, 65, 85, 0.3)",
            ),
            yaxis=dict(
                title=dict(text="True Positive Rate (TPR)", font=dict(color="#94a3b8", size=11)),
                range=[0, 1],
                tickfont=dict(color="#94a3b8"),
                gridcolor="rgba(51, 65, 85, 0.3)",
            ),
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(0, 0, 0, 0)",
            legend=dict(
                x=0.35,
                y=0.05,
                bgcolor="rgba(15, 23, 42, 0.8)",
                bordercolor="rgba(51, 65, 85, 0.5)",
                borderwidth=1,
                font=dict(color="#e2e8f0", size=10),
            ),
            margin=dict(l=40, r=20, t=45, b=40),
            height=360,
        )
        st.plotly_chart(
            fig_roc,
            width="stretch",
            alt="Kurva ROC evaluasi holdout model LightGBM dibanding baseline acak",
        )
    else:
        st.info("Data ROC curve tidak tersedia di laporan governance.")

# ------------------------------------------------------------------
# CHART 3: Global Aggregated SHAP Feature Importance (Top 12)
# ------------------------------------------------------------------
st.divider()
st.markdown("### 🌐 Kepentingan Fitur Global (Aggregated TreeSHAP — Top 12)")

global_shap = report.get("global_shap", {})
shap_features = global_shap.get("features", [])[:12]
if shap_features:
    st.caption(
        f"Agregasi `{global_shap.get('aggregation_method', 'mean_abs_sum_per_sample')}` "
        f"dari {global_shap.get('sample_size', n_test):,} sampel holdout "
        f"({global_shap.get('encoded_feature_count', '-')} kolom encoded → "
        f"{global_shap.get('parent_feature_count', '-')} fitur induk)."
    )
    ordered = list(reversed(shap_features))
    y_labels = [humanize_feature_name(item["feature"]) for item in ordered]
    x_vals = [float(item["mean_abs_shap"]) for item in ordered]
    custom = [
        (item["feature"], int(item.get("num_encoded_cols", 1)), int(item.get("rank", 0)))
        for item in ordered
    ]

    fig_global = go.Figure(
        go.Bar(
            y=y_labels,
            x=x_vals,
            orientation="h",
            text=[f"{v:.4f}" for v in x_vals],
            textposition="auto",
            textfont=dict(color="#f8fafc", size=10, family="monospace"),
            marker=dict(
                color=x_vals,
                colorscale="Blues",
                line=dict(color="rgba(255, 255, 255, 0.2)", width=1),
            ),
            customdata=custom,
            hovertemplate=(
                "<b>%{y}</b> (Rank #%{customdata[2]})<br>"
                "Fitur Induk: <code>%{customdata[0]}</code><br>"
                "Mean |SHAP| Sum: <b>%{x:.4f}</b><br>"
                "Encoded Cols: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig_global.update_layout(
        title=dict(
            text="Top 12 Fitur Induk Paling Berpengaruh (Global Mean |SHAP|)",
            font=dict(size=14, color="#f8fafc", family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            title=dict(text="Mean |SHAP| per Sampel (Log-Odds Margin)", font=dict(color="#94a3b8", size=11)),
            tickfont=dict(color="#94a3b8"),
            gridcolor="rgba(51, 65, 85, 0.3)",
        ),
        yaxis=dict(tickfont=dict(color="#f1f5f9", size=11), automargin=True),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        margin=dict(l=10, r=25, t=45, b=35),
        height=400,
    )
    st.plotly_chart(
        fig_global,
        width="stretch",
        alt="Grafik batang horizontal 12 fitur induk terpenting berdasarkan global TreeSHAP",
    )
else:
    st.info("Data global SHAP tidak tersedia di laporan governance.")

# ------------------------------------------------------------------
# DATA DRIFT MONITOR (PSI)
# ------------------------------------------------------------------
st.divider()
st.markdown("### 📡 Data Drift Monitor (Population Stability Index / PSI)")

batch_df = st.session_state.get("batch_df")
if batch_df is None or len(batch_df) == 0:
    st.info(
        "Belum ada data batch dianalisis — unggah atau muat dataset di halaman Batch Work Queue "
        "untuk menghitung drift PSI aktual."
    )
else:
    psi_res = gov_svc.compute_psi_drift(batch_df)
    overall = psi_res["overall_status"]
    max_psi = psi_res["max_psi"]
    tracked_rows = psi_res["tracked_rows"]

    d1, d2, d3 = st.columns(3)
    with d1:
        badge_cls = (
            "badge-low" if overall == "LOW_DRIFT"
            else "badge-mod" if overall == "MODERATE_DRIFT"
            else "badge-high"
        )
        icon = "🟢" if overall == "LOW_DRIFT" else "🟡" if overall == "MODERATE_DRIFT" else "🔴"
        st.html(
            f'<div class="metric-card">'
            f'<div class="metric-title">📡 Status Drift Keseluruhan</div>'
            f'<div class="metric-body"><div class="badge-pill {badge_cls}"><span>{icon}</span> {overall}</div></div>'
            f'<span class="metric-subtext">Ambang: &lt;0.10 Low | 0.10–0.25 Moderate | ≥0.25 High</span>'
            f'</div>'
        )
    with d2:
        render_metric_card(
            "📈 Max Feature PSI",
            f"{max_psi:.4f}",
            "Skor pergeseran distribusi tertinggi",
            color_class=(
                "metric-value-success" if overall == "LOW_DRIFT"
                else "metric-value-warning" if overall == "MODERATE_DRIFT"
                else "metric-value-danger"
            ),
        )
    with d3:
        render_metric_card(
            "🧾 Baris Batch Dianalisis",
            f"{tracked_rows:,}",
            "Dibandingkan terhadap baseline training",
            color_class="metric-value-info",
        )

    psi_features = psi_res.get("features", [])
    if psi_features:
        psi_df = pd.DataFrame(psi_features)
        psi_df["label"] = psi_df["feature"].map(humanize_feature_name)
        st.dataframe(
            psi_df[["feature", "label", "type", "psi", "status", "sample_size"]],
            column_config={
                "feature": st.column_config.TextColumn("Fitur Induk"),
                "label": st.column_config.TextColumn("Nama Bisnis"),
                "type": st.column_config.TextColumn("Tipe"),
                "psi": st.column_config.NumberColumn("PSI Score", format="%.4f"),
                "status": st.column_config.TextColumn("Status Drift"),
                "sample_size": st.column_config.NumberColumn("Sample Size"),
            },
            width="stretch",
            hide_index=True,
            alt="Tabel nilai PSI drift per fitur antara batch aktif dan distribusi baseline training",
        )

# ------------------------------------------------------------------
# BUSINESS GUARDRAILS & UNIT ECONOMICS POLICY
# ------------------------------------------------------------------
st.divider()
st.markdown("### 🛡️ Business Guardrails & Unit Economics Policy")

u1, u2, u3, u4 = st.columns(4)
u1.metric("Horizon Evaluasi", f"{econ.get('horizon_months', 12)} bulan")
u2.metric("Gross Margin Rate", f"{float(econ.get('gross_margin_rate', 0.30)) * 100:.0f}%")
u3.metric("Acceptance Rate", f"{float(econ.get('acceptance_rate', 0.50)) * 100:.0f}%")
u4.metric("Pagu Biaya Insentif", f"${float(econ.get('max_incentive_budget_usd', 20.0)):.2f}")

st.markdown(
    f"""
    1. **Pagu Biaya Retensi:** Biaya insentif atau voucher diskon dibatasi maksimal **${float(econ.get('max_incentive_budget_usd', 20.0)):.2f}** per pelanggan (default biaya intervensi evaluasi: **${float(econ.get('default_intervention_cost_usd', 20.0)):.2f}**).
    2. **Dukungan Counterfactual (Observational Proxy):** Agen retensi wajib memanggil simulasi pipeline ML asli (`simulate_churn_impact`) dan unit-economics (`calculate_retention_roi`) sebelum mengusulkan intervensi berbiaya.
    3. **Naskah Non-Akusatif & Privasi (PII):** Komunikasi pelanggan dilarang memuat istilah teknis *churn* atau *berhenti berlangganan*, dan `customer_id` di-mask (`CUST-ANON-XXXXXX`) sebelum dikirim ke prompt LLM eksternal.
    4. **Zero-Downtime Guarantee:** Mesin heuristik deterministik lokal menjamin halaman tetap berfungsi penuh ketika API pihak ketiga tidak tersedia.
    """
)

st.warning(
    "⚠️ **Disclaimer Metodologis (Observational Counterfactual Proxy):** Hasil dari `simulate_churn_impact` "
    "merepresentasikan *observational counterfactual proxy* berdasarkan korelasi historis model, "
    "**bukan** estimasi efek kausal (*treatment lift*) dari eksperimen A/B acak. Validasi uplift aktual "
    "melalui *controlled holdout experiment* sebelum ekspansi kampanye berskala penuh."
)
