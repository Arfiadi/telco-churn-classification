# System Design & Architecture Document: Telco Churn Intelligent Retention Platform (Phase 2)

**Date:** December 2026  
**Status:** Implemented, Remediated & Operational (`v2.2`)  
**Target Project:** `Telco Churn Classification & Decisioning`

---

## 1. Executive Summary & Vision

Pada **Fase 1** (diproduksi secara kanonis oleh `uv run python -m src.train`), repositori telah distandarisasi ke tingkat produksi (*production-grade*):
1. Seluruh transformasi fitur dienkapsulasi di [`src/transformers.py`](../src/transformers.py) tanpa kebocoran data (*zero data leakage*), memakai `SimpleImputer(strategy='median')` tanpa `StandardScaler` dan `OneHotEncoder(drop=None)`.
2. Ablasi 5-fold CV memenangkan set fitur **`full`** (53 kolom ter-encode → 23 fitur induk), dituning dengan Optuna TPE 25 trial (CV ROC-AUC `0.8501`), diaudit kalibrasi (`calibrator: None`), dan dievaluasi pada holdout `n = 1,409` (**ROC-AUC `0.8466`**, **PR-AUC `0.6618`**, **Brier `0.1352`**, **Log-Loss `0.4155`**, **ECE `0.0248`**).
3. Kebijakan klasifikasi dialihkan dari `0.50` (`$20,978.64` net profit) ke **Unified Unit Economics** (`src/services/economics.py`): ambang global optimal OOF **$\tau^* = 0.18$** (**`$29,044.35`**) dan benchmark **Customer-Specific EV** (`mean_threshold = 0.2447`, **`$30,062.45`**).

**Fase 2 mentransformasi model prediktif ini menjadi platform retensi cerdas (*Intelligent Retention Platform*)**:
> **Visi:** Menjawab *"Siapa yang berisiko churn?"* (LightGBM + Unit Economics), *"Mengapa mereka berisiko?"* (Aggregated Parent-Feature TreeSHAP), dan *"Intervensi apa yang paling menguntungkan serta aman?"* (PydanticAI Retention Copilot dengan guardrails terprogram & Exhaustive ROI Fallback Engine).

### Framing Transparency & Observational Counterfactual Caveat
* **Observational Counterfactual Proxy:** `simulate_churn_impact` menghasilkan *observational counterfactual proxy* (*upper-bound directional signal* dari model ML atas perubahan fitur profil), **bukan estimasi uplift kausal hasil A/B testing**. Seluruh output rencana retensi mencantumkan flag `is_observational_proxy=True`.
* **Asumsi Skenario Unit Economics:** Parameter `horizon_months=12`, `gross_margin_rate=0.30`, `acceptance_rate=0.50`, `max_incentive_budget_usd=$20.00`, dan `default_intervention_cost_usd=$20.00` adalah asumsi skenario bisnis yang dapat dikonfigurasi via `.env` — bukan kolom observasional dari dataset IBM Telco.
* **Global $\tau^*$ vs Customer-Specific EV:** Ambang global $\tau^* = 0.18$ menetapkan satu cut-off seragam untuk seluruh portofolio, sedangkan *customer-specific EV break-even threshold* ($\tau_i = C / (0.50 \cdot \text{MarginCLV}_i)$) menyesuaikan kelayakan intervensi terhadap margin masing-masing pelanggan.

---

## 2. System Requirements (SRS)

### 2.1. Functional Requirements (FR)

| ID | Modul | Deskripsi Kebutuhan (Implementasi Aktual) |
| :--- | :--- | :--- |
| **FR-1** | **Single Customer Profiler** | Input interaktif 19 parameter pelanggan (`pages/1_profiler.py`) dengan **auto-sinkronisasi dependensi layanan** (`PhoneService`/`MultipleLines`, `InternetService`/6 add-ons) agar selalu sesuai validasi lintas-kolom `CustomerProfile`. Mendukung konteks drill-down dari halaman Batch Queue. |
| **FR-2** | **Profit-Driven Decision Engine** | Evaluasi probabilitas terhadap $\tau^* = 0.18$ atau slider kustom, menampilkan keputusan (*"Intervene"* / *"Do Not Intervene"*), **`MarginCLV`**, *Margin-Adjusted Expected Loss*, dan **`customer_break_even_threshold`**. |
| **FR-3** | **Aggregated Explainable AI (XAI)** | Agregasi nilai TreeSHAP dari 53 kolom OHE ke **23 fitur induk** (`SHAPService`), menampilkan nilai asli (tidak diskalakan), top risk drivers & retention anchors, serta narasi Bahasa Indonesia sadar nilai & arah. |
| **FR-4** | **What-If Scenario Sandbox** | `@st.fragment` eksperimen perubahan fitur dengan estimasi biaya perk dinamis (`<= $20.00`, bundle cap saat multi-pilihan), mengecualikan add-on internet bila `InternetService == "No"`, serta disclaimer *observational counterfactual proxy*. |
| **FR-5** | **Agentic Retention Copilot** | Agen PydanticAI dengan `@agent.output_validator` (`ModelRetry`, tanpa *silent clamping*), wajib grounding tool `simulate_churn_impact` & `calculate_retention_roi` untuk intervensi berbayar pelanggan berisiko, pagu `$0.00–$20.00`, dan larangan kata `"churn"` / `"berhenti berlangganan"` pada `outreach_script`. |
| **FR-6** | **Batch Analysis & Priority Queue** | Pemuatan cepat `data/telco_churn.parquet` (atau CSV upload tervalidasi `validate_batch_dataframe`), pengurutan berdasarkan **Margin-Adjusted Expected Loss**, **4-tier priority queue** aktif, seleksi baris `st.dataframe(..., on_select="rerun")`, dan tombol **drill-down** langsung ke Profiler. |
| **FR-7** | **Retention Brief Export** | Ekspor **Markdown Retention Brief (`.md`)** (`btn_export_brief`, `text/markdown`) berisi profil, metrik risiko/CLV/break-even, top SHAP drivers & anchors, rekomendasi paket & biaya, proyeksi nilai bersih dengan caveat kontrafaktual, naskah outreach, dan `generation_source`. |

### 2.2. Non-Functional Requirements (NFR)

* **NFR-1 (Latency):**
  * Inferensi pipeline LightGBM di CPU: cepat/interaktif (`< 100 ms` per pelanggan tunggal).
  * Komputasi SHAP lokal: pra-inisialisasi `shap.TreeExplainer` melalui `@st.cache_resource` / singleton.
  * LLM Copilot: mengutamakan model latensi rendah **`gemini-2.5-flash-lite`** pada ladder aktif Gemini.
* **NFR-2 (Resource & Streamlit 2026 Standards):**
  * CPU-only, tanpa ketergantungan GPU.
  * Kepatuhan penuh `.agents/rules/streamlit.md`: `st.navigation`/`st.Page`, `@st.cache_data` (data Parquet & laporan governance JSON), `@st.cache_resource` (singleton service/model), `@st.fragment` (partial rerun What-If & Copilot), `st.session_state`, dan atribut `alt` pada visualisasi.
* **NFR-3 (Data Safety, Privacy & Credential Isolation):**
  * **PII Masking:** ID pelanggan disamarkan secara deterministik menjadi `CUST-ANON-<SHA256[:6].upper()>` sebelum dikirim ke prompt LLM eksternal.
  * **Session-Isolated API Keys:** `AgentService` menyimpan API key eksplisit hanya pada atribut instance — **nol mutasi `os.environ`**, sehingga sesi pengguna paralel tidak saling mencemari.
  * Sumber rahasia dibaca read-only dari input sesi UI, `.env` (`os.getenv`), atau `st.secrets`.
* **NFR-4 (Modularity & Resilience):**
  * Pemisahan tegas antara `src/train.py`, `src/services/` (UI-agnostic), `src/ui/`, dan `pages/`.
  * Fallback otomatis ke **Exhaustive ROI Optimizer** (`HeuristicRetentionEngine`) untuk garansi *zero-downtime*.

---

## 3. High-Level System Architecture

```mermaid
graph TD
    subgraph UI ["Presentation Layer (Streamlit 2026 Multi-Page)"]
        A0["app.py (st.navigation & st.Page)"]
        A1["pages/1_profiler.py<br/>(Synced Inputs, SHAP, What-If, Copilot, FR-7 Brief)"]
        A2["pages/2_batch_queue.py<br/>(Parquet/CSV Validator, 4-Tier Queue, Drill-Down)"]
        A3["pages/3_governance.py<br/>(Live Curves, Calibration, ROC, SHAP, PSI Drift)"]
        AU["src/ui/ (common.py, components.py, styles.py)"]
    end

    subgraph Service ["Service & Business Logic Layer (src/services/)"]
        B1["InferenceService<br/>(validate_batch_dataframe + optional PlattCalibrator)"]
        B2["economics.py<br/>(UnitEconomicsConfig, MarginCLV, EV & ROI)"]
        B3["SHAPService<br/>(53 -> 23 Parent Aggregated TreeSHAP)"]
        B4["GovernanceService<br/>(Live Report, Threshold Lookup, PSI Drift)"]
        B5["AgentService (PydanticAI)<br/>(PII Mask, Isolated Keys, @agent.output_validator)"]
        B6["HeuristicRetentionEngine<br/>(Exhaustive ROI Optimizer Fallback)"]
        B7["agent_tools.py & schemas.py<br/>(Catalog, Proxy Sim, Strict Pydantic v2)"]
    end

    subgraph Core ["ML Core & Canonical Artifacts"]
        C1["src/train.py & src/transformers.py"]
        C2["models/telco_churn_lgbm_pipeline.joblib<br/>(v2.2, calibrator: None, tau*: 0.18)"]
        C3["models/model_governance_report.json"]
        C4["data/telco_churn.parquet"]
    end

    subgraph External ["Active Multi-Provider LLM Gateway"]
        D1["Primary: Google Gemini<br/>(gemini-2.5-flash-lite -> 2.5-flash -> flash-latest)"]
        D2["Failover: OpenRouter<br/>(openrouter/free -> gemma-4-31b -> gemma-4-26b)"]
    end

    A0 --> A1 & A2 & A3
    AU -.-> A1 & A2 & A3
    A1 --> B1 & B3 & B5
    A2 -->|Parquet/Upload| B1
    A2 -->|drilldown_profile| A1
    A3 --> B4
    A2 -.->|batch_df for PSI| B4

    B1 --> B2 & C2
    B3 --> B1 & C2
    B4 --> C3
    B5 --> B7 & B6
    B7 --> B1 & B2
    C1 --> C2 & C3 & C4

    B5 -->|Primary| D1
    D1 -.->|Error/429| D2
    D2 -.->|Offline/No Key| B6
```

---

## 4. Detailed Component Design

### 4.1. Core Serving Pipeline (`InferenceService` & `economics.py`)
* **Strict Schema Validation:** [`CustomerProfile`](../src/services/schemas.py) memvalidasi seluruh 19 fitur mentah serta dependensi lintas-kolom (`validate_service_dependencies`): `PhoneService="No"` memaksa `MultipleLines="No phone service"`, dan `InternetService="No"` memaksa seluruh 6 add-on internet bernilai `"No internet service"` (dan sebaliknya).
* **Batch Validation:** `validate_batch_dataframe(df)` memeriksa kekosongan DataFrame, keberadaan 19 kolom fitur wajib, dan parseabilitas numerik `tenure`, `MonthlyCharges`, `TotalCharges` (mentoleransi string kosong/`NaN` pada `TotalCharges`).
* **Contoh Output Payload Aktual (Persona `P-01-TECH-FRICT`, `tau* = 0.18`):**
  ```json
  {
    "customer_id": "P-01-TECH-FRICT",
    "churn_probability": 0.7437,
    "optimal_threshold": 0.18,
    "decision": "INTERVENE",
    "margin_clv": 306.0,
    "expected_loss": 227.56,
    "customer_break_even_threshold": 0.1307,
    "risk_level": "HIGH_RISK"
  }
  ```
* **Priority Queue (4-Tier Aktif di `pages/2_batch_queue.py`):**
  * `P1 - Kritis (High Value)`: `risk_level == "HIGH_RISK"` (`prob >= 0.60`) **dan** `expected_loss >= $150.00`
  * `P2 - Prioritas Tinggi`: `risk_level == "HIGH_RISK"`
  * `P3 - Waspada (Intervene)`: `risk_level == "MODERATE_RISK"` (`tau <= prob < 0.60`)
  * `P4 - Monitoring Rutin`: `risk_level == "LOW_RISK"` (`prob < tau`)

### 4.2. Parent-Feature Aggregated Explainability (`SHAPService`)
* Membangun pemetaan dinamis `OneHotEncoder` → fitur induk langsung dari `preprocessor.transformers_` (mendukung `drop=None`, `drop='first'`, `drop='if_binary'`, dan nested `Pipeline`).
* Menjumlahkan nilai SHAP lintas kolom OHE per fitur induk (*exact Shapley additivity*), menjaga nilai fitur asli dari `X_fe` tanpa z-score leakage, dan memetakan seluruh **23 fitur induk** ke narasi Bahasa Indonesia sadar nilai **dan** arah.
* Apabila kalibrator eksternal diaktifkan di masa mendatang, docstring eksplisit menyatakan bahwa nilai SHAP mencerminkan *log-odds margin* model LightGBM yang mendasarinya.

### 4.3. Agentic Retention Copilot (`AgentService` & `HeuristicRetentionEngine`)
* **Programmatic Guardrails (`@agent.output_validator`):**
  1. Menolak migrasi/downgrade kontrak pada pelanggan dengan `Contract` `One year` atau `Two year` (memicu `ModelRetry`).
  2. Menolak penawaran add-on internet (`PERK-TECH-SEC-BUNDLE`, `PERK-DEVICE-PROTECT`, atau kata kunci terkait) saat `InternetService == "No"`.
  3. Untuk pelanggan berisiko yang diberi penawaran berbayar (`cost > 0`), mewajibkan `simulate_churn_impact` dan `calculate_retention_roi` telah dipanggil dan angkanya cocok dalam toleransi `±0.02` (probabilitas) dan `±$2.00` (net value).
  4. Menolak biaya di luar `$0.00–$20.00` via `ModelRetry` (**tanpa silent clamping**).
  5. `RetentionPlan` memvalidasi `simulated_churn_prob` di `[0, 1]`, melarang kata `"churn"` / `"berhenti berlangganan"` pada `outreach_script`, menyertakan `selected_perk_id`, dan mengunci `is_observational_proxy=True`.
* **Active LLM Ladder & Fallback:**
  * **Primary (Gemini):** `GEMINI_MODEL` (default `gemini-2.5-flash-lite`) → `gemini-2.5-flash` → `gemini-flash-latest`.
  * **Secondary (OpenRouter):** `openrouter/free` → `google/gemma-4-31b-it:free` → `google/gemma-4-26b-a4b-it:free`.
  * **Offline Deterministic Fallback (`HeuristicRetentionEngine`):** *Exhaustive ROI Optimizer* atas seluruh penawaran yang memenuhi syarat (`get_eligible_retention_offers`); memilih paket dengan `projected_net_value_usd > 0.0` tertinggi (tie-break: kecocokan top-3 parent feature SHAP), atau `PERK-LOYALTY-VIP` (`$0.00`) jika pelanggan berisiko rendah atau tidak ada paket berbayar yang menghasilkan EV positif.

### 4.4. Live Governance & Drift Monitoring (`GovernanceService`)
* Memuat [model_governance_report.json](../models/model_governance_report.json) (nol rumus kurva sintetis).
* `get_metrics_at_threshold(threshold, source='holdout'|'oof')` melayani lookup dinamis untuk slider `pages/3_governance.py` beserta delta terhadap baseline `0.50`.
* `compute_psi_drift(batch_df)` menghitung PSI pada 6 fitur baseline dengan penghalusan `eps=1e-4` dan klasifikasi `LOW_DRIFT` (`<0.10`), `MODERATE_DRIFT` (`<0.25`), `HIGH_DRIFT` (`>=0.25`).

---

## 5. Technology Stack Final

| Layer | Teknologi | Peran & Alasan Pemilihan |
| :--- | :--- | :--- |
| **Presentation (UI)** | **Streamlit (Modern 2026)** | `st.navigation`/`st.Page`, `@st.fragment`, `@st.cache_data`/`@st.cache_resource`, `st.dataframe` row selection. |
| **Data Format** | **Apache Parquet (`pyarrow`)** | Pemuatan lokal cepat & hemat memori (`data/telco_churn.parquet`). |
| **ML Core & Tuning** | **LightGBM + Scikit-Learn + Optuna** | CPU-first, bebas leakage (`src/train.py`), tuning TPE 25 trial, audit kalibrasi Brier/ECE. |
| **Explainability** | **SHAP (`TreeExplainer`)** | Agregasi exact 53→23 parent features & narasi sadar nilai/arah. |
| **Unit Economics** | **`src/services/economics.py`** | Satu sumber kebenaran `MarginCLV`, EV, break-even threshold, portfolio profit, & ROI. |
| **Agentic Framework** | **PydanticAI + Pydantic v2** | Native tool calling, `RunContext`, `@agent.output_validator`, `ModelRetry`, strict schemas. |
| **LLM Gateway** | **Google Gemini & OpenRouter** | Primer: `gemini-2.5-flash-lite` ladder; Failover: `openrouter/free` ladder. |
| **Fail-Safe Layer** | **`HeuristicRetentionEngine`** | Exhaustive ROI optimizer lokal deterministik untuk garansi *zero-downtime*. |
| **Packaging & Tests** | **`uv` (`pyproject.toml`, `uv.lock`) + `pytest`** | Reproduksibilitas lingkungan deterministik & automated regression suite. |

---

## 6. Status Eksekusi & Arsitektur Selesai

* [x] **Canonical Training Pipeline (`src/train.py`):** Parquet export, feature ablation (`full`), Optuna TPE (25 trials), calibration audit (`none`), learning curve, OOF $\tau^* = 0.18$, holdout audit (`ROC-AUC 0.8466`), global SHAP & PSI baselines.
* [x] **Unified Economics & Strict Contracts:** `src/services/economics.py`, `src/services/schemas.py`, `tests/test_economics.py`.
* [x] **Remediated XAI & Security:** `SHAPService` parent-feature aggregation, PII masking `CUST-ANON-<hash6>`, session-isolated API keys, active Gemini ladder, `@agent.output_validator` (`ModelRetry`), `HeuristicRetentionEngine` ROI optimizer.
* [x] **Live Governance & Multi-Page Streamlit UI:** `GovernanceService`, `pages/1_profiler.py` (auto-sync + What-If dynamic cost + FR-7 Markdown export), `pages/2_batch_queue.py` (validation + 4-tier queue + drill-down), `pages/3_governance.py` (real curves + calibration + ROC + SHAP + PSI drift).
* [ ] **Next Roadmap (Opsional):** Eksplorasi integrasi Agentic RAG pada [docs/agentic_rag_upgrade_plan.md](../docs/agentic_rag_upgrade_plan.md).
