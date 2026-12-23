"""Page 2: Batch Churn Analysis & Work Queue Priority."""

from pathlib import Path
import pandas as pd
from pydantic import ValidationError
import streamlit as st

from src.services.inference_service import validate_batch_dataframe
from src.services.schemas import CustomerProfile
from src.ui.common import load_services, render_sidebar
from src.ui.components import render_metric_card
from src.ui.styles import apply_custom_css

# Apply custom styling
apply_custom_css()

# Render shared sidebar & load services
custom_threshold, _, _ = render_sidebar()
inf_svc, _, _ = load_services()
econ = inf_svc.economics_config

st.subheader("📁 Batch Churn Analysis & Work Queue Priority Table")
st.write(
    "Unggah file CSV pelanggan atau gunakan dataset bawaan (Parquet) untuk menghasilkan "
    "skor risiko massal dan menyusun antrean kerja retensi berbasis margin."
)


@st.cache_data
def load_sample_batch(limit: int = 50) -> tuple[pd.DataFrame | None, str]:
    """Load sample customer batch preferring Parquet over CSV for memory efficiency."""
    parquet_path = Path("data/telco_churn.parquet")
    csv_path = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path).head(limit), str(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path).head(limit), str(csv_path)
    return None, ""


def _build_profile_from_row(row_dict: dict) -> dict:
    """Convert a batch table row dict into a clean CustomerProfile-compatible dict."""
    raw_id = row_dict.get("customer_id")
    if raw_id is None or (isinstance(raw_id, float) and pd.isna(raw_id)) or str(raw_id).strip() == "":
        raw_id = row_dict.get("customerID", "CUST-UNKNOWN")
    customer_id = str(raw_id) if raw_id is not None else "CUST-UNKNOWN"

    total_raw = row_dict.get("TotalCharges", 0.0)
    if total_raw is None or (isinstance(total_raw, float) and pd.isna(total_raw)):
        total_charges = 0.0
    elif isinstance(total_raw, str) and total_raw.strip() == "":
        total_charges = 0.0
    else:
        total_charges = float(total_raw)
    total_charges = max(0.0, min(10000.0, total_charges))

    monthly_raw = row_dict.get("MonthlyCharges", 0.0)
    monthly_charges = float(0.0 if pd.isna(monthly_raw) else monthly_raw)
    tenure_raw = row_dict.get("tenure", 0)
    tenure = int(0 if pd.isna(tenure_raw) else tenure_raw)
    senior_raw = row_dict.get("SeniorCitizen", 0)
    senior = int(0 if pd.isna(senior_raw) else senior_raw)

    valid_fields = set(CustomerProfile.model_fields.keys())
    clean: dict = {}
    for key in valid_fields:
        if key == "customer_id":
            clean[key] = customer_id
        elif key == "TotalCharges":
            clean[key] = total_charges
        elif key == "MonthlyCharges":
            clean[key] = monthly_charges
        elif key == "tenure":
            clean[key] = tenure
        elif key == "SeniorCitizen":
            clean[key] = senior
        elif key in row_dict:
            clean[key] = row_dict[key]

    # Validate cross-field rules strictly before handing off to Profiler
    return CustomerProfile(**clean).model_dump()


col_btn1, _ = st.columns([1, 2])
with col_btn1:
    use_sample = st.button(
        "Muat sampel dataset (Top 50 pelanggan)",
        icon=":material/download:",
        key="btn_load_sample",
    )

uploaded_file = st.file_uploader(
    "Atau unggah file CSV pelanggan (maks. 500MB):",
    type=["csv"],
    key="batch_file_uploader",
)

if use_sample:
    sample_df, source_path = load_sample_batch(50)
    if sample_df is not None:
        is_valid, val_errors = validate_batch_dataframe(sample_df)
        if is_valid:
            st.session_state["batch_df"] = sample_df
            st.session_state["_last_upload_token"] = "__sample__"
            st.info(f"Memuat {len(sample_df)} baris sampel dari `{source_path}`.")
        else:
            st.error("Dataset sampel gagal validasi:\n- " + "\n- ".join(val_errors))
    else:
        st.error(
            "File data sampel tidak ditemukan di `data/telco_churn.parquet` maupun "
            "`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`."
        )
elif uploaded_file is not None:
    upload_token = getattr(uploaded_file, "file_id", f"{uploaded_file.name}:{uploaded_file.size}")
    if upload_token != st.session_state.get("_last_upload_token"):
        max_bytes = 500 * 1024 * 1024
        if uploaded_file.size > max_bytes:
            st.error("Ukuran file melebihi batas 500MB. Gunakan chunking atau dataset lebih kecil.")
        else:
            try:
                candidate_df = pd.read_csv(uploaded_file)
                is_valid, val_errors = validate_batch_dataframe(candidate_df)
                if not is_valid:
                    st.error(
                        "File CSV tidak valid dan **tidak** diproses (data batch sebelumnya tetap dipertahankan):\n- "
                        + "\n- ".join(val_errors)
                    )
                else:
                    st.session_state["batch_df"] = candidate_df
                    st.session_state["_last_upload_token"] = upload_token
                    st.success(f"Berhasil memuat dan memvalidasi {len(candidate_df)} baris.")
            except Exception as exc:
                st.error(f"Gagal membaca file CSV: {exc}")

df_to_process = st.session_state.get("batch_df")

if df_to_process is not None and len(df_to_process) > 0:
    with st.spinner("Menjalankan inferensi LightGBM batch & menyusun antrean prioritas..."):
        scored_df = inf_svc.predict_batch(df_to_process, custom_threshold=custom_threshold)

    # Summary Metrics
    b1, b2, b3, b4 = st.columns(4)
    total_cust = len(scored_df)
    intervene_cnt = int((scored_df["decision"] == "INTERVENE").sum())
    total_loss_at_risk = float(scored_df[scored_df["decision"] == "INTERVENE"]["expected_loss"].sum())

    with b1:
        render_metric_card(
            "👥 Total Pelanggan",
            f"{total_cust:,}",
            "Batch Terproses",
            color_class="metric-value-info",
        )
    with b2:
        pct_intervene = intervene_cnt / max(total_cust, 1) * 100
        render_metric_card(
            "🚨 Perlu Intervensi",
            f"{intervene_cnt:,}",
            f"{pct_intervene:.1f}% dari Total Batch",
            color_class="metric-value-danger",
        )
    with b3:
        render_metric_card(
            "💸 Margin-Adjusted Loss at Risk",
            f"${total_loss_at_risk:,.2f}",
            f"P(churn) × MarginCLV ({econ.gross_margin_rate * 100:.0f}% margin)",
            color_class="metric-value-warning",
        )
    with b4:
        render_metric_card(
            "🎯 Decision Threshold",
            f"{custom_threshold:.2f}",
            f"Optimal Global: {inf_svc.optimal_threshold:.2f}",
            color_class="metric-value-info",
        )

    # Customer Prioritization Mechanism (all 4 tiers strictly reachable)
    def assign_priority(row) -> str:
        if row["risk_level"] == "HIGH_RISK" and row["expected_loss"] >= 150.0:
            return "P1 - Kritis (High Value)"
        if row["risk_level"] == "HIGH_RISK":
            return "P2 - Prioritas Tinggi"
        if row["risk_level"] == "MODERATE_RISK":
            return "P3 - Waspada (Intervene)"
        return "P4 - Monitoring Rutin"

    scored_df["priority_tier"] = scored_df.apply(assign_priority, axis=1)

    # Sort & Filter Controls
    col_filter, col_sort = st.columns([1, 1])
    with col_filter:
        risk_filter = st.selectbox(
            "Filter berdasarkan Kategori Urgensi:",
            ["SEMUA", "HIGH_RISK", "MODERATE_RISK", "LOW_RISK"],
            key="batch_risk_filter",
            help="Saring daftar akun berdasarkan tingkat risiko yang diprediksi model.",
        )
    with col_sort:
        sort_by = st.selectbox(
            "Urutkan Antrean Berdasarkan:",
            [
                "Potensi Kerugian (Expected Loss)",
                "Probabilitas Churn",
                "Tagihan Bulanan (Monthly Charges)",
            ],
            index=0,
            key="batch_sort_by",
            help="Prioritaskan akun bernilai margin tinggi untuk memaksimalkan ROI retensi.",
        )

    # Apply Filtering
    if risk_filter != "SEMUA":
        display_df = scored_df[scored_df["risk_level"] == risk_filter].copy()
    else:
        display_df = scored_df.copy()

    # Apply Sorting
    if sort_by == "Potensi Kerugian (Expected Loss)":
        display_df = display_df.sort_values(by="expected_loss", ascending=False)
    elif sort_by == "Probabilitas Churn":
        display_df = display_df.sort_values(by="churn_probability", ascending=False)
    else:
        display_df = display_df.sort_values(by="MonthlyCharges", ascending=False)

    display_df = display_df.reset_index(drop=True)

    # Columns to display
    display_cols = [
        c
        for c in [
            "priority_tier",
            "customerID",
            "customer_id",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "churn_probability",
            "decision",
            "risk_level",
            "margin_clv",
            "expected_loss",
            "customer_break_even_threshold",
        ]
        if c in display_df.columns
    ]

    st.markdown("#### 📋 Antrean Kerja Tindakan Retensi")
    st.caption(
        "**Expected Loss** adalah **Margin-Adjusted Expected Loss** (`P(churn) × MarginCLV`) "
        f"dengan `gross_margin_rate={econ.gross_margin_rate * 100:.0f}%` dan horizon {econ.horizon_months} bulan. "
        "Pilih satu baris untuk membuka analisis mendalam di Single Customer Profiler."
    )

    selection_event = st.dataframe(
        display_df[display_cols],
        column_config={
            "priority_tier": st.column_config.TextColumn("Prioritas Tindakan"),
            "customerID": st.column_config.TextColumn("Customer ID"),
            "customer_id": st.column_config.TextColumn("Customer ID"),
            "tenure": st.column_config.NumberColumn("Tenure (Bln)"),
            "Contract": st.column_config.TextColumn("Tipe Kontrak"),
            "MonthlyCharges": st.column_config.NumberColumn("Biaya Bulanan ($)", format="$%.2f"),
            "churn_probability": st.column_config.ProgressColumn(
                "Probabilitas Churn",
                help="Prediksi peluang pelanggan menghentikan layanan",
                format="%.1f%%",
                min_value=0.0,
                max_value=1.0,
            ),
            "decision": st.column_config.TextColumn("Keputusan"),
            "risk_level": st.column_config.TextColumn("Tingkat Risiko"),
            "margin_clv": st.column_config.NumberColumn("Margin CLV ($)", format="$%.2f"),
            "expected_loss": st.column_config.NumberColumn("Margin Expected Loss ($)", format="$%.2f"),
            "customer_break_even_threshold": st.column_config.NumberColumn(
                "Break-Even τᵢ",
                format="%.3f",
                help="Ambang probabilitas impas khusus pelanggan ini.",
            ),
        },
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="batch_queue_table",
        alt="Tabel antrean kerja prioritas retensi pelanggan",
    )

    selected_rows = []
    if selection_event is not None and hasattr(selection_event, "selection"):
        selected_rows = list(getattr(selection_event.selection, "rows", []) or [])

    act_col1, act_col2 = st.columns([1, 1])
    with act_col1:
        if st.button(
            "Analisis pelanggan terpilih di profiler",
            icon=":material/person_search:",
            type="primary",
            disabled=(len(selected_rows) == 0),
            key="btn_drilldown_profiler",
            use_container_width=True,
        ):
            sel_idx = selected_rows[0]
            if 0 <= sel_idx < len(display_df):
                try:
                    profile_dict = _build_profile_from_row(display_df.iloc[sel_idx].to_dict())
                    st.session_state["drilldown_profile"] = profile_dict
                    st.switch_page("pages/1_profiler.py")
                except (ValidationError, ValueError, TypeError) as exc:
                    st.error(f"Baris terpilih gagal dikonversi ke CustomerProfile: {exc}")
    with act_col2:
        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh antrean kerja retensi terurut (CSV)",
            data=csv_data,
            file_name="telco_retention_work_queue.csv",
            mime="text/csv",
            icon=":material/download:",
            key="btn_download_batch_csv",
            use_container_width=True,
            help="Unduh data antrean kerja ini untuk ditugaskan langsung ke tim Customer Success.",
        )
