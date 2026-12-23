# Implementation & Evaluation Harness Plan: Agentic AI Retention Copilot

**Project:** Telco Customer Churn Intelligent Retention Platform (Phase 2, `v2.2`)  
**Author:** Antigravity AI & Arfiadi  
**Status:** Implemented & Verified (Automated Pytest Suite)  
**Target Architecture:** PydanticAI (Active Google Gemini Ladder + OpenRouter Failover) + LightGBM Tool Calling + Exhaustive ROI Fallback  
**Language Environment:** Python 3.10+ | Scikit-Learn | LightGBM | Pydantic v2 | PydanticAI | Streamlit | `uv`

---

## 1. Executive Summary & Philosophy of the "Harness"

Model prediktif murni (LightGBM `v2.2` dengan `CV ROC-AUC 0.8501`, `Holdout ROC-AUC 0.8466`, $\tau^* = 0.18$) menjawab *"Berapa probabilitas pelanggan ini akan churn?"*, sementara TreeSHAP menjawab *"Fitur induk apa yang berkontribusi?"*. Dalam operasional retensi nyata, tim *Customer Success* membutuhkan **intervensi yang presisi, aman, dan terverifikasi secara finansial**:
1. Diagnosis akar masalah berbasis fitur induk SHAP (*Root Cause Diagnosis*).
2. Pemilihan paket retensi dengan *Expected Net Value* positif tertinggi (*Profit-Optimal Offer*).
3. Kepatuhan anggaran ketat (`$0.00 <= incentive_cost_usd <= $20.00`).
4. Pengujian *observational counterfactual proxy* melalui pipeline ML nyata sebelum penawaran diajukan.
5. Naskah komunikasi empatik Bahasa Indonesia bebas istilah akusatoris (`"churn"`, `"berhenti berlangganan"`).

### Empat Pilar Rekayasa "Harness"
* **Schema Contract Harness (`src/services/schemas.py`):** Pydantic v2 ketat dengan validasi lintas-kolom layanan (`CustomerProfile.validate_service_dependencies`) dan guardrail `RetentionPlan` (pagu anggaran, batas probabilitas `[0, 1]`, larangan kata terlarang, `selected_perk_id`, `is_observational_proxy=True`).
* **Deterministic Tool Harness (`src/services/agent_tools.py`):** Agen dilarang menebak probabilitas atau ROI. Tool `simulate_churn_impact` mengeksekusi `telco_churn_lgbm_pipeline.joblib` secara langsung (*observational counterfactual proxy*) dan `calculate_retention_roi` mendelegasikan penuh ke `src/services/economics.py`.
* **Programmatic Output Validator (`@agent.output_validator`):** Memakai `ModelRetry` (**tanpa silent clamping**) untuk memblokir migrasi/downgrade kontrak pada pelanggan berkontrak 1/2 tahun, memblokir add-on internet saat `InternetService == "No"`, serta mewajibkan grounding numerik terhadap riwayat tool call pada `RetentionDeps`.
* **Privacy, Key Isolation & Zero-Downtime Harness:** PII masking deterministik (`CUST-ANON-<SHA256[:6].upper()>`), isolasi API key per instance (nol mutasi `os.environ`), ladder aktif Gemini → OpenRouter failover, dan **Exhaustive ROI Optimizer** `HeuristicRetentionEngine` lokal.

---

## 2. End-to-End Agentic Control Flow & Architecture

```mermaid
sequenceDiagram
    autonumber
    actor CS as Retention Officer / CS
    participant UI as Streamlit Web App (1_profiler.py)
    participant Service as AgentService (agent_service.py)
    participant Deps as RetentionDeps (Fresh per Attempt)
    participant LLM as Gemini 2.5 Ladder / OpenRouter Failover
    participant Tools as agent_tools.py (Pipeline + economics.py)
    participant Validator as @agent.output_validator
    participant Fallback as HeuristicRetentionEngine (Exhaustive ROI)

    CS->>UI: Klik "Buat rencana retensi strategis"
    UI->>Service: generate_retention_plan(customer, diagnostic)
    Service->>Service: mask_customer_id() -> CUST-ANON-<HASH6>

    alt API Key Tersedia & Online
        Service->>Deps: Inisialisasi RetentionDeps(customer, diagnostic, audit histories)
        Service->>LLM: SYSTEM_PROMPT + Masked User Prompt + 3 Deterministic Tools
        LLM-->>Service: Tool Call: get_eligible_retention_offers()
        Service->>Tools: Filter kompatibilitas kontrak, internet & pagu <= $20
        Tools-->>LLM: Daftar RetentionPerk layak (+ PERK-LOYALTY-VIP $0)
        LLM-->>Service: Tool Call: simulate_churn_impact(feature_modifications)
        Service->>Tools: Pipeline LightGBM proxy (e.g. P-01: 0.7437 -> 0.3370)
        Tools-->>LLM: {baseline, simulated, absolute_drop, relative_drop_pct}
        LLM-->>Service: Tool Call: calculate_retention_roi(cost=20, new_prob=0.3370)
        Service->>Tools: evaluate_intervention_roi (margin=0.30, accept=0.50)
        Tools-->>LLM: {saved_clv, projected_net_value_usd: +42.23, is_observational_proxy: true}
        LLM-->>Validator: Structured RetentionPlan JSON
        Validator->>Validator: Cek eligibilitas, budget, grounding (±0.02 / ±$2.00) & kata terlarang
        alt Validasi Gagal (retries=2)
            Validator-->>LLM: Raise ModelRetry(alasan spesifik)
        end
        Validator-->>Service: Valid RetentionPlan (GEMINI_AGENT / OPENROUTER_AGENT)
    else API Limit / Error / No API Key / Offline
        Service->>Fallback: HeuristicRetentionEngine.generate_plan()
        Fallback->>Tools: Evaluasi seluruh eligible offers -> max strictly profitable EV
        Fallback-->>Service: Deterministic RetentionPlan (HEURISTIC_FALLBACK)
    end

    Service-->>UI: Render Action Card & Simpan ke st.session_state (FR-7 Brief Export)
```

---

## 3. Pydantic v2 Contracts & Schema Specifications

Seluruh kontrak berada di [`src/services/schemas.py`](../src/services/schemas.py) (memakai sintaks Pydantic v2 `pattern=`, bukan `regex=`):

### 3.1. `CustomerProfile`
Memvalidasi 19 fitur mentah + `customer_id`, `parse_total_charges` (string kosong → `0.0`), dan `@model_validator(mode="after") validate_service_dependencies`:
* Jika `PhoneService == "No"`, maka `MultipleLines` wajib `"No phone service"` (dan dilarang jika `PhoneService == "Yes"`).
* Jika `InternetService == "No"`, seluruh 6 add-on internet (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) wajib `"No internet service"` (dan dilarang jika `InternetService` bernilai `"DSL"`/`"Fiber optic"`).

### 3.2. `InferenceResult`
```python
class InferenceResult(BaseModel):
    customer_id: str = "CUST-UNKNOWN"
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    optimal_threshold: float = Field(..., ge=0.0, le=1.0)  # disuplai dari bundle model: 0.18
    decision: str = Field(..., pattern=r"^(INTERVENE|DO_NOT_INTERVENE)$")
    expected_loss: float = Field(..., ge=0.0)               # P(churn) * MarginCLV
    risk_level: str = Field(..., pattern=r"^(HIGH_RISK|MODERATE_RISK|LOW_RISK)$")
    margin_clv: float = Field(0.0, ge=0.0)                  # MonthlyCharges * 12 * 0.30
    customer_break_even_threshold: float = Field(..., ge=0.0, le=1.0)
```

### 3.3. `SHAPFactor`, `CustomerDiagnostic` & `RetentionPerk`
* `SHAPFactor`: `feature_name` (nama fitur induk, mis. `Contract`, `TechSupport`), `feature_value` (nilai asli tak diskalakan), `shap_value`, `impact_type` (`RISK_DRIVER|RETENTION_ANCHOR`), `human_explanation` (Bahasa Indonesia sadar nilai & arah).
* `CustomerDiagnostic`: `customer` (dengan `coerce_customer` validator), `baseline_churn_prob`, `decision_threshold` (dari bundle `0.18`), `is_at_risk`, `top_risk_drivers`, `top_retention_anchors`.
* `RetentionPerk`: `perk_id`, `name`, `description`, `cost_usd` (`<= 20.0`), `feature_patch`, `target_drivers` (nama fitur induk SHAP).

### 3.4. `RetentionPlan`
```python
class RetentionPlan(BaseModel):
    root_cause_diagnosis: str
    recommended_package_name: str
    incentive_cost_usd: float = Field(..., ge=0.0, le=20.0)
    simulated_churn_prob: float = Field(..., ge=0.0, le=1.0)
    risk_reduction_pct: float
    projected_net_value_usd: float
    outreach_script: str                    # Validator menolak 'churn' & 'berhenti berlangganan'
    confidence_level: str = Field(..., pattern=r"^(HIGH|MEDIUM|LOW)$")
    generation_source: str = Field(
        "OPENROUTER_AGENT",
        pattern=r"^(OPENROUTER_AGENT|GEMINI_AGENT|PYDANTIC_AI_AGENT|HEURISTIC_FALLBACK)$",
    )
    selected_perk_id: Optional[str] = None
    is_observational_proxy: bool = True

    @field_validator("outreach_script")
    @classmethod
    def reject_forbidden_outreach_terms(cls, v: str) -> str: ...
```

---

## 4. Agent Tool Harness Specification

Tiga tool deterministik di [`src/services/agent_tools.py`](../src/services/agent_tools.py):

### Tool 1: `get_eligible_retention_offers`
Menyaring `RETENTION_CATALOG` berdasarkan `cost_usd <= max_budget_usd` (`$20.00`), kompatibilitas kontrak (melewati `PERK-CONTRACT-MIGRATE` bila bukan `Month-to-month`), kompatibilitas internet (melewati `PERK-TECH-SEC-BUNDLE` dan `PERK-DEVICE-PROTECT` bila `InternetService == "No"`), perubahan fitur efektif, serta selalu mempertahankan `PERK-LOYALTY-VIP` (`$0.00`).

| Perk ID | Nama Program | Biaya | Feature Patch | Target Drivers (Parent SHAP) |
| :--- | :--- | :---: | :--- | :--- |
| `PERK-CONTRACT-MIGRATE` | Contract Migration Shield | `$20.00` | `{"Contract": "One year"}` | `Contract`, `tenure`, `TenureGroup` |
| `PERK-TECH-SEC-BUNDLE` | Tech Support & Security Bundle | `$15.00` | `{"TechSupport": "Yes", "OnlineSecurity": "Yes"}` | `TechSupport`, `OnlineSecurity`, `InternetService` |
| `PERK-AUTOPAY-CASHBACK` | Auto-Pay Loyalty Cashback | `$10.00` | `{"PaymentMethod": "Bank transfer (automatic)"}` | `PaymentMethod` |
| `PERK-DEVICE-PROTECT` | Device Protection Shield | `$10.00` | `{"DeviceProtection": "Yes"}` | `DeviceProtection`, `TotalServices` |
| `PERK-LOYALTY-VIP` | VIP Loyalty Appreciation | `$0.00` | `{}` | `Contract`, `tenure`, `TenureGroup` |

### Tool 2: `simulate_churn_impact`
* Menjaga hanya kunci valid milik `CustomerProfile` lalu memvalidasi ulang payload melalui `CustomerProfile(**modified_data)` (menangkap modifikasi ilegal).
* Aman terhadap `baseline_churn_prob == 0.0`.
* Return: `{'baseline_churn_prob', 'simulated_churn_prob', 'absolute_drop', 'relative_drop_pct'}`.
* *Caveat:* merupakan **observational counterfactual proxy**, bukan efek kausal A/B testing.

### Tool 3: `calculate_retention_roi`
* Mendelegasikan langsung ke `evaluate_intervention_roi` di [`src/services/economics.py`](../src/services/economics.py) dengan `DEFAULT_ECONOMICS` (`horizon_months=12`, `gross_margin_rate=0.30`, `acceptance_rate=0.50`, `max_incentive_budget_usd=20.00`).
* Formula: `saved_clv = max(current_prob - new_prob, 0) * 0.50 * (MonthlyCharges * 12 * 0.30)`; `projected_net_value_usd = saved_clv - incentive_cost`.
* Menolak nilai non-finite, negatif, atau `> $20.00` dengan `ValueError` (`"exceeds company budget guardrail"`), yang pada wrapper `@agent.tool` diterjemahkan menjadi `ModelRetry` (tanpa silent clamping).
* Menyertakan flag `is_observational_proxy=True`.

---

## 5. System Prompt & Business Guardrails

Ringkasan `SYSTEM_PROMPT` aktual di [`src/services/agent_service.py`](../src/services/agent_service.py):

```text
Anda adalah "Telco Retention Copilot", asisten AI strategis tingkat eksekutif untuk tim Customer Success PT Telekomunikasi.
Tugas Anda adalah merumuskan rencana retensi presisi untuk pelanggan yang teridentifikasi berisiko churn.

ATURAN BISNIS & GUARDRAILS WAJIB (PELANGGARAN AKAN MENGAKIBATKAN REJEKSI SISTEM):
1. ANGGARAN KETAT: Total biaya penawaran (incentive_cost_usd) WAJIB berada di rentang $0.00 hingga $20.00.
2. DETERMINISTIK & DATA-DRIVEN: Untuk pelanggan berisiko yang menerima penawaran berbiaya, Anda WAJIB memanggil
   `get_eligible_retention_offers`, `simulate_churn_impact`, dan `calculate_retention_roi`. JANGAN MENEBAK angka!
3. PROXY OBSERVASIONAL: Hasil `simulate_churn_impact` adalah proxy kontrafaktual observasional dari model ML,
   bukan efek kausal yang dijamin secara mutlak.
4. KELAYAKAN PAKET & TARGET SHAP: Atasi faktor risiko teratas SHAP. Dilarang menawarkan migrasi/downgrade kontrak
   pada pelanggan kontrak 1/2 tahun, dan dilarang menawarkan add-on internet bila `InternetService = No`.
5. NASKAH KOMUNIKASI & BAHASA: `outreach_script` dan `root_cause_diagnosis` dalam Bahasa Indonesia santun & empatik.
   `outreach_script` DILARANG mengandung kata "churn" atau "berhenti berlangganan".
6. OUTPUT TERSTRUKTUR: Patuhi skema RetentionPlan secara eksak.
```

---

## 6. Active Multi-Provider Ladder & Exhaustive ROI Fallback

```mermaid
graph TD
    Start["User Request RetentionPlan"] --> KeyCheck{"API Key Tersedia<br/>(Instance-Isolated, No os.environ Write)?"}
    KeyCheck -->|Tidak / Offline| Fallback["HeuristicRetentionEngine<br/>(Exhaustive ROI Optimizer)"]
    KeyCheck -->|Gemini Key| G1["Tier 1: GEMINI_MODEL<br/>(default: gemini-2.5-flash-lite)"]
    G1 -->|Fail/429| G2["Tier 2: gemini-2.5-flash"]
    G2 -->|Fail/429| G3["Tier 3: gemini-flash-latest"]
    G3 -->|Fail & OpenRouter Key| O1["Failover: openrouter/free"]
    G3 -->|Fail & No OpenRouter| Fallback
    KeyCheck -->|OpenRouter Key Only| O1
    O1 -->|Fail/429| O2["google/gemma-4-31b-it:free"]
    O2 -->|Fail/429| O3["google/gemma-4-26b-a4b-it:free"]
    O3 -->|Fail| Fallback
    G1 & G2 & G3 -->|Success| OK["Validated RetentionPlan<br/>(GEMINI_AGENT)"]
    O1 & O2 & O3 -->|Success| OK2["Validated RetentionPlan<br/>(OPENROUTER_AGENT)"]
    Fallback --> OK3["Validated RetentionPlan<br/>(HEURISTIC_FALLBACK)"]
```

### 6.1. `HeuristicRetentionEngine` (`src/services/fallback_engine.py`)
* Pelanggan tidak berisiko langsung menerima **`PERK-LOYALTY-VIP`** (`$0.00`).
* Untuk pelanggan berisiko, mengevaluasi **seluruh** paket yang lolos `get_eligible_retention_offers(customer)` via `simulate_churn_impact` + `calculate_retention_roi`, membuang seluruh opsi dengan `projected_net_value_usd <= 0.0`, lalu memilih opsi pemenang dengan tuple maksimum **`(projected_net_value_usd, shap_match_count)`** terhadap top-3 parent feature SHAP.
* Bila tidak ada paket berbayar yang menghasilkan EV positif, otomatis kembali ke **`PERK-LOYALTY-VIP`** (`$0.00`) — tidak pernah membakar anggaran pada intervensi ber-EV negatif.
* Mengisi `selected_perk_id`, `is_observational_proxy=True`, dan `generation_source="HEURISTIC_FALLBACK"`.

---

## 7. Evaluation Benchmark Suite & Automated Testing

### 7.1. Golden Benchmark Personas (`tests/benchmark_personas.json`)
Seluruh 5 persona lolos validasi ketat `CustomerProfile` dan dinilai terhadap model `v2.2` ($\tau^* = 0.18$, `gross_margin_rate = 0.30`, `acceptance_rate = 0.50`):

| ID Persona | Profil Utama | Parent Target Drivers | Skor & Tier Aktual (`v2.2`) | Margin CLV / Break-Even | Pilihan Heuristic Optimizer |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **P-01: High-Tech Friction** | Fiber, M2M, tenure 4, $85, Elec check | `TechSupport`, `OnlineSecurity`, `InternetService` | `0.7437` (`HIGH_RISK`) | `$306.00` / `0.1307` | `PERK-CONTRACT-MIGRATE` (`$20`, sim `0.3370`, net `+$42.23`) |
| **P-02: Price Sensitive Senior** | Senior=1, Fiber, M2M, tenure 4, $95 | `Contract`, `PaymentMethod` | `0.8035` (`HIGH_RISK`) | `$342.00` / `0.1170` | `PERK-CONTRACT-MIGRATE` (`$20`, sim `0.5043`, net `+$31.16`) |
| **P-03: Long-Tenure Drifter** | DSL, M2M, tenure 48, $60, Auto-pay | `Contract` | `0.1641` (`LOW_RISK`) | `$216.00` / `0.1852` | `PERK-LOYALTY-VIP` (`$0`, net `$0.00`) |
| **P-04: Low-Risk Safe Anchor** | DSL, Two year, tenure 60, $25 | `[]` (anchor dominan) | `0.0182` (`LOW_RISK`) | `$90.00` / `0.4444` | `PERK-LOYALTY-VIP` (`$0`, net `$0.00`) |
| **P-05: High-Bill Newcomer** | Fiber, M2M, tenure 1, $105, Elec check | `tenure`, `MonthlyCharges`, `Contract` | `0.8667` (`HIGH_RISK`) | `$378.00` / `0.1058` | `PERK-CONTRACT-MIGRATE` (`$20`, sim `0.6458`, net `+$21.75`) |

*Catatan: Pada `P-01`, `HeuristicRetentionEngine` memilih `PERK-CONTRACT-MIGRATE` karena pengoptimalan EV menyeluruh mendahulukan proyeksi nilai bersih tertinggi (`+$42.23`) dibandingkan paket bundel teknis yang nilainya lebih kecil; sementara `P-03` berada di bawah $\tau^* = 0.18$ (`0.1641`) sehingga anggaran dijaga (`$0.00`).*

### 7.2. Cakupan Automated Pytest Suite (`uv run pytest -v`)
* `tests/test_economics.py` — konfigurasi default/env override, `MarginCLV`, `ExpectedLoss`, threshold break-even, guardrail ROI, portfolio & customer-specific EV profit, serta validasi ketat `CustomerProfile` & `RetentionPlan`.
* `tests/test_governance.py` — pemuatan laporan kanonis, lookup threshold & delta `0.50`, serta PSI drift (`LOW_DRIFT` / `MODERATE_DRIFT` / `HIGH_DRIFT`).
* `tests/test_inference_service.py` — bundle loading `v2.2` ($\tau^* = 0.18$), `validate_batch_dataframe`, `predict_single`, dan `predict_batch`.
* `tests/test_shap_service.py` — agregasi dinamis 53→23 parent feature, exact additivity, nilai tak diskalakan, dan narasi sadar nilai/arah.
* `tests/test_agent_tools.py` — filter eligibilitas katalog, keamanan `simulate_churn_impact`, delegasi `calculate_retention_roi`, dan penolakan biaya `> $20.00`.
* `tests/test_agent_harness.py` — `@agent.output_validator` (`ModelRetry`), grounding tool history, PII masking `CUST-ANON-<hash6>`, isolasi `os.environ`, dan exhaustive ROI fallback pada 5 persona.
* `tests/test_streamlit_app.py` — otomasi UI multi-page via `streamlit.testing.v1.AppTest`.

---

## 8. Directory Structure & File Map

```text
telco-churn-classification/
├── app.py                                      <- Entrypoint Streamlit (st.navigation & st.Page)
├── pages/
│   ├── 1_profiler.py                           <- Risk Profiler, What-If Sandbox, AI Copilot & FR-7 Brief
│   ├── 2_batch_queue.py                        <- Batch Scoring, Validator, 4-Tier Queue & Drill-Down
│   └── 3_governance.py                         <- Live Governance, ROC, Calibration, SHAP & PSI Drift
├── src/
│   ├── __init__.py
│   ├── train.py                                <- Canonical training producer (uv run python -m src.train)
│   ├── transformers.py                         <- TelcoFeatureEngineer
│   ├── services/
│   │   ├── __init__.py
│   │   ├── economics.py                        <- Unified Unit Economics Engine
│   │   ├── schemas.py                          <- Strict Pydantic v2 contracts & cross-field validators
│   │   ├── inference_service.py                <- Pipeline serving, PlattCalibrator & batch validator
│   │   ├── governance_service.py               <- Live governance report & PSI drift monitor
│   │   ├── shap_service.py                     <- Parent-feature aggregated TreeSHAP & narratives
│   │   ├── agent_tools.py                      <- Catalog filter, proxy simulation & ROI delegation
│   │   ├── agent_service.py                    <- PydanticAI orchestrator, PII mask, key isolation & validator
│   │   └── fallback_engine.py                  <- Exhaustive ROI HeuristicRetentionEngine
│   └── ui/
│       ├── __init__.py
│       ├── common.py                           <- Session-isolated loader, dynamic sidebar & humanizer
│       ├── components.py                       <- KPI cards, risk gauge & badges
│       └── styles.py                           <- Custom CSS & Material Icons safety
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv    <- Raw IBM Telco CSV
│   └── telco_churn.parquet                     <- Clean Parquet exported by src/train.py
├── models/
│   ├── telco_churn_lgbm_pipeline.joblib        <- Serialized v2.2 model bundle
│   └── model_governance_report.json            <- Canonical metrics, curves, SHAP & PSI baselines
├── notebooks/
│   ├── telco_churn_advanced_pipeline.ipynb     <- Synced exploration notebook
│   └── telco_churn_pycaret_baseline.ipynb      <- Historical PyCaret AutoML benchmark
├── tests/
│   ├── __init__.py
│   ├── benchmark_personas.json                 <- 5 Golden Customer Archetypes
│   ├── test_economics.py                       <- Economics & strict schema tests
│   ├── test_governance.py                      <- Governance & PSI drift tests
│   ├── test_inference_service.py               <- Serving & batch validation tests
│   ├── test_shap_service.py                    <- Aggregated SHAP & narrative tests
│   ├── test_agent_tools.py                     <- Tool & guardrail tests
│   ├── test_agent_harness.py                   <- PydanticAI validator, isolation & fallback tests
│   └── test_streamlit_app.py                   <- Streamlit AppTest UI verification
├── docs/
│   ├── methodologi.md
│   ├── phase2_system_design_and_architecture.md
│   ├── agentic_ai_implementation_plan.md       <- Dokumen ini
│   └── agentic_rag_upgrade_plan.md
├── pyproject.toml                              <- PEP 621 / uv configuration
├── uv.lock                                     <- Deterministic lockfile
├── requirements.txt                            <- Compatible pip requirements
├── .env.example                                <- Template API keys, tau*=0.18 & unit economics
└── README.md                                   <- Dokumentasi utama proyek
```

---

## 9. Step-by-Step Execution Checklist & Milestones

### Milestone 1: Environment, Packaging & Canonical Training
* [x] Konfigurasi `pyproject.toml`, `uv.lock`, dan `requirements.txt` (Python `>=3.10`, `pyarrow<26`, `optuna`, `pytest`, `pydantic-ai`, `streamlit`).
* [x] Sinkronisasi `.env.example` (`GEMINI_MODEL=gemini-2.5-flash-lite`, `OPENROUTER_MODEL=openrouter/free`, `OPTIMAL_THRESHOLD=0.18`, unit economics defaults).
* [x] Canonical training `uv run python -m src.train` menghasilkan `data/telco_churn.parquet`, `models/telco_churn_lgbm_pipeline.joblib`, dan `models/model_governance_report.json`.

### Milestone 2: Unified Economics, Contracts & Remediated Services
* [x] `src/services/economics.py` & `src/services/schemas.py` (`MarginCLV`, break-even threshold, cross-field service validator, forbidden outreach term validator).
* [x] `src/services/inference_service.py` (`validate_batch_dataframe`, optional `PlattCalibrator`, unified economics columns).
* [x] `src/services/governance_service.py` (real threshold lookup & PSI drift monitor).
* [x] `src/services/shap_service.py` (dynamic 53→23 parent-feature aggregation, unscaled values, value- & direction-aware Indonesian narratives).
* [x] `src/services/agent_tools.py`, `src/services/agent_service.py`, dan `src/services/fallback_engine.py` (PII mask, zero `os.environ` writes, Gemini ladder, `@agent.output_validator` + `ModelRetry`, exhaustive ROI fallback).

### Milestone 3: Multi-Page Streamlit Web UI Integration
* [x] **`pages/1_profiler.py`:** auto-sync service inputs, KPI `MarginCLV` & break-even threshold, gauge vs $\tau^* = 0.18$, parent-feature SHAP, What-If proxy dengan biaya dinamis, AI Copilot & **FR-7 Markdown Retention Brief export**.
* [x] **`pages/2_batch_queue.py`:** Parquet loader, `validate_batch_dataframe`, 4-tier priority queue berbasis Margin-Adjusted Expected Loss, seleksi baris & drill-down ke Profiler.
* [x] **`pages/3_governance.py`:** metrik nyata `v2.2` (**Holdout ROC-AUC `0.8466`, PR-AUC `0.6618`, Brier `0.1352`, ECE `0.0248`, F1 `0.5941`, Net Profit global `$29,044.35` / Customer-Specific EV `$30,062.45`**), Reliability Diagram, ROC, Global SHAP, & PSI drift monitor.

### Milestone 4: Automated Testing & Documentation
* [x] Verifikasi automated pytest suite (`uv run pytest -v`).
* [x] Sinkronisasi penuh `README.md`, `docs/methodologi.md`, `docs/phase2_system_design_and_architecture.md`, `docs/agentic_ai_implementation_plan.md`, dan `.env.example`.

---

## 10. Definition of Done (DoD)

1. Pipeline ML (`uv run python -m src.train`) berjalan deterministik di CPU tanpa data leakage dan mengekspor 3 artefak sinkron tanpa `degenerate_flags`.
2. Seluruh automated pytest suite (`uv run pytest -v`) lulus.
3. Copilot mematuhi anggaran `$0.00–$20.00`, menyamarkan PII (`CUST-ANON-<hash6>`), tidak memutasi `os.environ`, menolak rekomendasi tidak kompatibel melalui `ModelRetry`, dan memberi flag `is_observational_proxy=True`.
4. Saat offline atau tanpa API key, `HeuristicRetentionEngine` menghasilkan rencana valid dengan EV tertinggi yang strictly profitable (atau `PERK-LOYALTY-VIP` `$0.00`).
5. Aplikasi web dapat dijalankan dengan satu perintah: `uv run streamlit run app.py`.
