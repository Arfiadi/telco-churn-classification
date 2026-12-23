# Telco Customer Churn: Predictive Pipeline & Profit-Driven Decisioning

> **Proyek AI & Data Science:** Arsitektur *Intelligent Retention* & Penerapan Machine Learning End-to-End dengan Data IBM Telco Customer Churn (`v2.2`).
> **Dokumentasi Lengkap:** Detail arsitektur data science, kamus variabel, audit pencegahan *data leakage*, kalibrasi probabilitas, dan evaluasi unit economics tersedia di [docs/methodologi.md](docs/methodologi.md), desain sistem Fase 2 di [docs/phase2_system_design_and_architecture.md](docs/phase2_system_design_and_architecture.md), serta rencana & *harness* Agentic AI di [docs/agentic_ai_implementation_plan.md](docs/agentic_ai_implementation_plan.md).
> **Live Demo (Web App):** [https://telco-churn-agent-support.streamlit.app/](https://telco-churn-agent-support.streamlit.app/)

---

## 1. Problem Statement & Business Objective

Pada industri telekomunikasi berbasis langganan, mempertahankan pelanggan lama (*retention*) umumnya jauh lebih hemat biaya daripada mengakuisisi pelanggan baru (*acquisition*).

Proyek ini mengatasi kelemahan pemodelan churn konvensional melalui empat pilar utama:
1. **Pencegahan Data Leakage & Reproduksibilitas:** Seluruh rekayasa fitur, imputasi, dan one-hot encoding dienkapsulasi ke dalam `sklearn.pipeline.Pipeline` yang dihasilkan dari satu *canonical training producer* (`uv run python -m src.train`).
2. **Rekayasa Fitur Perilaku:** Menambahkan indikator keterikatan ekosistem layanan (`TotalServices`), pengeluaran historis (`AverageMonthlyCost`), fluktuasi tagihan (`MonthlyChargesRatio`), dan kohort masa langganan (`TenureGroup`).
3. **Unit Economics & Thresholding Berbasis Profit:** Mengganti threshold default `0.50` dengan *margin-adjusted* Expected Value menggunakan satu sumber kebenaran (`src/services/economics.py`), mencakup ambang global optimal Out-Of-Fold ($\tau^* = 0.18$) dan *customer-specific EV break-even thresholding* (rerata `0.2447`).
4. **Explainable AI & Guarded Agentic AI:** Mengagregasi nilai TreeSHAP ke level fitur induk (*parent features*) dengan narasi Bahasa Indonesia yang sadar nilai & arah, serta orkestrasi Copilot retensi berbasis PydanticAI dengan validasi terprogram dan fallback deterministik offline.

---

## 2. Alur Metodologi & Arsitektur Solusi

```text
Raw Data: data/WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 x 21)
       │
       ▼  [src/train.py — Canonical Producer: uv run python -m src.train]
[Stateless Cleaning & Parquet Export]
  - Coerce TotalCharges blanks (11 baris) -> NaN
  - Map Churn Yes/No -> 1/0
  - Export -> data/telco_churn.parquet
       │
       ▼
[Stratified Train-Test Split] (80% Train: 5,634 | 20% Holdout: 1,409 | seed=42)
       │
       ├──────────────────────────────────────────────────────┐
       ▼ (Training & CV Pipeline)                             ▼ (Holdout Evaluation)
[TelcoFeatureEngineer] (src/transformers.py)             [Unseen Holdout Inference]
  - TotalServices, AverageMonthlyCost,                     - ROC-AUC: 0.8466
    MonthlyChargesRatio, TenureGroup                       - PR-AUC:  0.6618
       │                                                   - Brier:   0.1352
       ▼                                                   - LogLoss: 0.4155
[ColumnTransformer] (Tanpa StandardScaler)                 - ECE:     0.0248 (10 bins)
  - Num (6):  SimpleImputer(strategy='median')                │
  - Cat (17): OneHotEncoder(drop=None,                        ▼
              sparse_output=False, handle_unknown='ignore') [Holdout Portfolio Policies]
  -> 53 encoded cols -> 23 parent features                  - Default 0.50:      $20,978.64
       │                                                    - Global tau* = 0.18: $29,044.35
       ▼                                                    - Cust-Specific EV:   $30,062.45
[5-Fold CV Feature Ablation] (full vs pruned)
  -> Winner: full (ROC-AUC 0.8370, Brier 0.1410)
       │
       ▼
[LightGBM Classifier + Optuna TPE] (25 trials, 5-fold Stratified CV)
  -> Best CV ROC-AUC: 0.8501
       │
       ▼
[Inner 5-Fold OOF Calibration Audit] (Raw vs Platt vs Isotonic)
  -> Selected: none (calibrator: None; raw Brier 0.13364)
       │
       ▼
[Learning Curve Diagnostics] (n=4,507: train 0.8679 vs val 0.8502, gap 0.0178)
       │
       ▼
[OOF Profit Threshold Optimization] -> Optimal Global tau* = 0.18
       │
       ▼
[Global Aggregated TreeSHAP + PSI Baselines] (53 cols -> 23 parent features)
       │
       ▼
[Synchronous Artifact Export]
  - data/telco_churn.parquet
  - models/telco_churn_lgbm_pipeline.joblib
  - models/model_governance_report.json
```

---

## 3. Rekayasa Fitur (Domain Feature Engineering)

Empat variabel baru dibentuk melalui custom transformer [`TelcoFeatureEngineer`](src/transformers.py):
* **`TotalServices`:** Akumulasi layanan aktif (`Yes`) dari 8 fitur layanan (`PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`). Mengukur *switching barrier* pelanggan.
* **`AverageMonthlyCost`:** Rata-rata pengeluaran bulanan historis ($\text{TotalCharges} / \max(\text{tenure}, 1)$, fallback ke `MonthlyCharges` saat `TotalCharges` bernilai `NaN`).
* **`MonthlyChargesRatio`:** Rasio tagihan berjalan terhadap rata-rata historis ($\text{MonthlyCharges} / \max(\text{AverageMonthlyCost}, 1)$). Nilai $> 1.0$ menandakan kenaikan tagihan dibanding riwayat.
* **`TenureGroup`:** Kohort masa langganan (`New`: `0–12` bulan, `Growing`: `13–24`, `Mature`: `25–48`, `Loyal`: `> 48`).

---

## 4. Evaluasi Model & Dampak Bisnis

Seluruh angka berikut diambil langsung dari artefak kanonis [model_governance_report.json](models/model_governance_report.json) (diproduksi oleh `uv run python -m src.train`, `degenerate_flags: []`).

### A. Metrik Teknis Pemodelan & Audit Pipeline

* **Feature Set Ablation (5-Fold CV pada `X_train`):**
  * `full` (6 numerik, 17 kategorikal → 53 kolom ter-encode): mean ROC-AUC **`0.8370`** (`±0.0092`), Brier **`0.1410`**, Log-Loss **`0.4355`**.
  * `pruned` (tanpa `TotalCharges` dan `TenureGroup`; 5 numerik, 16 kategorikal): mean ROC-AUC **`0.8357`** (`±0.0068`), Brier **`0.1412`**, Log-Loss **`0.4379`**.
  * **Pemenang:** **`full`** (aturan: pilih `pruned` hanya jika penurunan AUC `<= 0.002` **dan** Brier `<= full`).
* **Optimasi Hyperparameter (Optuna TPE, 25 trial, 5-Fold Stratified CV):** Best CV ROC-AUC **`0.8501`** (`n_estimators=140`, `learning_rate=0.0333`, `max_depth=3`, `num_leaves=16`, `min_child_samples=15`, `subsample=0.6651`, `subsample_freq=1`, `colsample_bytree=0.8593`, `reg_alpha=0.3760`, `reg_lambda=4.4033`).
* **Audit Kalibrasi Probabilitas (Inner 5-Fold CV pada prediksi raw OOF `X_train`):**

| Metode Kalibrasi | Brier Score (OOF) | Log-Loss (OOF) | ECE 10-bin (OOF) | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Raw LightGBM** | **0.13364** | 0.41202 | 0.00996 | **Terpilih (`calibrator: None`)** |
| Platt Scaling | 0.13373 | 0.41194 | 0.01074 | Tidak disimpan (selisih Brier `-0.000092`) |
| Isotonic Regression | 0.13432 | 0.41609 | 0.00974 | Tidak disimpan |

*Aturan seleksi: simpan kalibrator hanya jika peningkatan Brier OOF atas raw `> 0.001`. Probabilitas raw LightGBM sudah terkalibrasi baik sehingga `calibrator: None` dipilih.*

* **Evaluasi Holdout Test Set (`n = 1,409` pelanggan unseen):**
  * **ROC-AUC:** **`0.8466`** (`0.846568`)
  * **PR-AUC (Average Precision):** **`0.6618`** (`0.661767`)
  * **Brier Score:** **`0.1352`** (`0.135168`, raw = calibrated)
  * **Log-Loss:** **`0.4155`** (`0.415473`, raw = calibrated)
  * **ECE (10 bins):** **`0.0248`** (`0.024805`, raw = calibrated)
  * **F1 pada $\tau^* = 0.18$:** **`0.5941`**
* **Learning Curve (5-Fold CV ROC-AUC):** pada kapasitas penuh (`n = 4,507`), Train AUC **`0.8679`** (`±0.0025`) vs Validation AUC **`0.8502`** (`±0.0120`), *generalization gap* **`0.0178`**.
* **Historical AutoML Benchmark (PyCaret Baseline Notebook):** pada eksplorasi awal [telco_churn_pycaret_baseline.ipynb](notebooks/telco_churn_pycaret_baseline.ipynb), `Gradient Boosting Classifier` mencatat AUC `0.8471` (default) dan `~0.8509` (tuned), namun LightGBM murni tanpa *wrapper* dipilih karena dukungan native `TreeSHAP`, kecepatan histogram-based split, dan enkapsulasi pipeline bebas *leakage*.

### B. Evaluasi Finansial (Unified Unit Economics)

> **Transparansi Skenario & Caveat Kausal:**
> * **Asumsi Skenario Bisnis:** Parameter unit economics (`horizon_months = 12`, `gross_margin_rate = 0.30`, `acceptance_rate = 0.50`, `max_incentive_budget_usd = $20.00`, `default_intervention_cost_usd = $20.00`) merupakan **asumsi simulasi skenario**, bukan variabel observasional dari dataset mentah IBM Telco.
> * **Proxy Kontrafaktual Observasional:** Fungsi `simulate_churn_impact` menghitung **observational counterfactual proxy** (*upper-bound directional signal* dari model ML atas perubahan fitur profil), **bukan efek kausal hasil eksperimen A/B / uplift modeling**.
> * **Perbedaan Global $\tau^*$ vs Customer-Specific EV:** Ambang global $\tau^* = 0.18$ menerapkan satu batas probabilitas seragam bagi seluruh pelanggan (dipilih pada OOF `X_train` dengan net profit `$124,652.28`, mengintervensi `2,865/5,634` atau `50.9%`). Sebaliknya, kebijakan **Customer-Specific EV** menghitung titik impas personal setiap pelanggan ($\tau_i = \frac{C}{p_{\text{save}} \cdot \text{MarginCLV}_i}$, rerata `0.2447`), sehingga menghindari biaya `$20` pada pelanggan bermargin rendah sambil tetap menangkap pelanggan bermargin tinggi dengan risiko moderat.

**Formula Unified Unit Economics ([economics.py](src/services/economics.py)):**
* $\text{MarginCLV}_i = \text{MonthlyCharges}_i \times 12 \times 0.30$
* $\text{ExpectedLoss}_i = P(\text{churn}_i) \times \text{MarginCLV}_i$
* $\text{SavedMargin}_{\text{TP}} = 0.50 \times \text{MarginCLV}_i$
* $\text{NetProfit} = \sum_{i \in \text{TP}} (0.50 \times \text{MarginCLV}_i) - (\text{TP} + \text{FP}) \times \$20.00$

**Perbandingan Kebijakan Portofolio pada Holdout Test Set (`n = 1,409` pelanggan, 374 churner aktual):**

| Kebijakan Keputusan | Threshold | Net Profit | Biaya Intervensi | Margin Terselamatkan | ROI Multiple | Intervensi (TP / FP) | Recall | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tanpa Intervensi (Baseline) | N/A | $0.00 | $0.00 | $0.00 | 0.00x | 0 (0 / 0) | 0.0% | 0.0% | 0.0000 |
| Default Threshold ML | 0.50 | $20,978.64 | $5,760.00 | $26,738.64 | 4.64x | 288 (193 / 95) | 51.6% | 67.0% | 0.5831 |
| **Optimal Global ($\tau^*$ OOF)** | **0.18** | **$29,044.35** | **$14,400.00** | **$43,444.35** | **3.02x** | **720 (325 / 395)** | **86.9%** | **45.1%** | **0.5941** |
| **Customer-Specific EV** | **Mean 0.2447** | **$30,062.45** | **$14,020.00** | **$44,082.45** | **3.14x** | **701 (314 / 387)** | **84.0%** | **44.8%** | **0.5842** |

*Dibandingkan threshold default `0.50`, kebijakan optimal global $\tau^* = 0.18$ meningkatkan net profit sebesar **`+$8,065.71`** dan menangkap **`+132`** calon churner tambahan. Kebijakan **Customer-Specific EV** mencapai profit tertinggi (**`+$9,083.81`** vs `0.50`; **`+$1,018.10`** vs global `0.18`) dengan 19 intervensi lebih sedikit (`-$380.00` biaya).*

---

## 5. Interpretasi Model (Aggregated Parent-Feature TreeSHAP)

[`SHAPService`](src/services/shap_service.py) menggabungkan kembali seluruh kolom One-Hot (`drop=None`, 53 kolom) menjadi **23 fitur induk** (*exact Shapley additivity*) dan menampilkan nilai asli yang tidak diskalakan beserta narasi Bahasa Indonesia yang **sadar nilai & arah** (memperbaiki bug penjelasan one-hot terbalik seperti kasus `TechSupport=Yes`).

**Top 10 Fitur Induk Global SHAP (`mean_abs_sum_per_sample`, Holdout `n = 1,409`):**

| Rank | Fitur Induk | Mean \|SHAP\| | Jumlah Kolom Ter-encode |
| :---: | :--- | :---: | :---: |
| 1 | `Contract` | 0.7515 | 3 |
| 2 | `tenure` | 0.3352 | 1 |
| 3 | `OnlineSecurity` | 0.2662 | 3 |
| 4 | `InternetService` | 0.1902 | 3 |
| 5 | `TechSupport` | 0.1715 | 3 |
| 6 | `PaymentMethod` | 0.1529 | 4 |
| 7 | `MonthlyCharges` | 0.1341 | 1 |
| 8 | `PaperlessBilling` | 0.0961 | 2 |
| 9 | `AverageMonthlyCost` | 0.0922 | 1 |
| 10 | `MultipleLines` | 0.0639 | 3 |

*Statistik empiris dataset IBM Telco (verifikasi deskriptif):*
* **Faktor Risiko Utama (+ Churn):** Kontrak `Month-to-month` (churn `42.7%`), internet `Fiber optic` (churn `41.9%`), metode bayar `Electronic check` (churn `45.3%`), dan pelanggan tanpa add-on layanan (`TotalServices == 0`, churn `43.8%`).
* **Faktor Pelindung Utama (- Churn):** Kontrak `Two year` (churn `2.8%`) dan `One year` (churn `11.3%`), masa langganan panjang (`tenure`), serta adopsi proteksi (`OnlineSecurity` & `TechSupport`, `TotalServices >= 7` churn `10.0%`).
* **Kontribusi Fitur Rekayasa:** `AverageMonthlyCost` menempati **Rank #9** SHAP (`0.0922`), `MonthlyChargesRatio` berada di Rank #14 (`0.0334`, korelasi linier terhadap churn `+0.0117`), `TenureGroup` di Rank #18 (`0.0109`), dan `TotalServices` di Rank #22 (`0.0027`).

---

## 6. Struktur File Repository

```text
telco-churn-classification/
├── app.py                                      <- Entrypoint Streamlit (Modern st.navigation & st.Page)
├── pages/
│   ├── 1_profiler.py                           <- Profiler risiko tunggal, What-If sandbox, AI Copilot & export brief
│   ├── 2_batch_queue.py                        <- Validasi & skoring batch, 4-tier priority queue, drill-down
│   └── 3_governance.py                         <- Governance live, kurva ROC/kalibrasi/profit, SHAP & PSI drift
├── src/
│   ├── __init__.py
│   ├── train.py                                <- Canonical training producer (ablation, Optuna, calibrator, export)
│   ├── transformers.py                         <- Custom transformer (TelcoFeatureEngineer)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── economics.py                        <- Unified Unit Economics (MarginCLV, EV, portfolio profit, ROI)
│   │   ├── schemas.py                          <- Kontrak Pydantic v2 ketat & cross-field service validator
│   │   ├── inference_service.py                <- Pipeline serving, PlattCalibrator, validate_batch_dataframe
│   │   ├── governance_service.py               <- Live governance loader, threshold lookup & PSI drift monitor
│   │   ├── shap_service.py                     <- Parent-feature aggregated TreeSHAP & narasi sadar nilai/arah
│   │   ├── agent_tools.py                      <- Tool deterministik (catalog filter, what-if proxy, ROI)
│   │   ├── agent_service.py                    <- PydanticAI orchestrator, PII mask, key isolation & output_validator
│   │   └── fallback_engine.py                  <- Exhaustive ROI Optimizer (HeuristicRetentionEngine)
│   └── ui/
│       ├── __init__.py
│       ├── common.py                           <- Session-isolated loader, sidebar dinamis & humanize 23 parent features
│       ├── components.py                       <- KPI cards, risk gauge & decision badge
│       └── styles.py                           <- Custom glassmorphism CSS & perlindungan ikon Material
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv    <- Dataset mentah lokal IBM Telco (7,043 baris)
│   └── telco_churn.parquet                     <- Dataset bersih hasil ekspor src/train.py (PyArrow)
├── models/
│   ├── telco_churn_lgbm_pipeline.joblib        <- Bundle model v2.2 (pipeline, calibrator, tau*, economics, metadata)
│   └── model_governance_report.json            <- Sumber kebenaran metrik, kurva, SHAP global & baseline PSI
├── notebooks/
│   ├── telco_churn_advanced_pipeline.ipynb     <- Notebook eksplorasi sinkron dengan src/train.py & src/transformers.py
│   └── telco_churn_pycaret_baseline.ipynb      <- Benchmark historis AutoML (PyCaret 10-Fold CV)
├── tests/
│   ├── __init__.py
│   ├── benchmark_personas.json                 <- 5 persona pelanggan sintetis (parent feature drivers)
│   ├── test_economics.py                       <- Unit test unit economics & validasi skema ketat
│   ├── test_governance.py                      <- Unit test GovernanceService, laporan & PSI drift
│   ├── test_inference_service.py               <- Unit test pipeline serving & validasi batch
│   ├── test_shap_service.py                    <- Unit test agregasi parent-feature SHAP & narasi
│   ├── test_agent_tools.py                     <- Unit test katalog, simulasi what-if & guardrail ROI
│   ├── test_agent_harness.py                   <- Unit test PydanticAI validator, PII mask, isolasi key & fallback
│   └── test_streamlit_app.py                   <- Pengujian otomasi UI via Streamlit AppTest
├── docs/
│   ├── methodologi.md                          <- Dokumentasi metodologi, ablasi, kalibrasi & unit economics
│   ├── phase2_system_design_and_architecture.md <- Desain arsitektur, keamanan & caveat Fase 2
│   ├── agentic_ai_implementation_plan.md       <- Spesifikasi harness PydanticAI & guardrail
│   └── agentic_rag_upgrade_plan.md             <- Roadmap pengembangan Agentic RAG
├── pyproject.toml                              <- Konfigurasi dependensi PEP 621 / uv
├── uv.lock                                     <- Lockfile dependensi deterministik (uv)
├── requirements.txt                            <- Daftar dependensi pip kompatibel
├── .env.example                                <- Template konfigurasi API key & unit economics
└── README.md                                   <- Dokumentasi utama proyek
```

---

## 7. Pelatihan Ulang & Penggunaan Model untuk Inferensi

### Reproduksi Pipeline Kanonis (`src/train.py`)
```bash
uv run python -m src.train
```
Perintah ini menjalankan pembersihan data & ekspor `data/telco_churn.parquet`, ablasi fitur, tuning Optuna TPE (25 trial), audit kalibrasi, optimasi threshold OOF, evaluasi holdout, komputasi SHAP global & baseline PSI, lalu mengekspor `models/telco_churn_lgbm_pipeline.joblib` dan `models/model_governance_report.json` secara sinkron.

### Inferensi Serving (Python)
```python
import joblib
import pandas as pd

# Muat bundle artefak v2.2
pack = joblib.load("models/telco_churn_lgbm_pipeline.joblib")
pipeline = pack["pipeline"]
calibrator = pack["calibrator"]          # None (raw probabilities terpilih)
threshold = pack["optimal_threshold"]    # 0.18
economics = pack["economics_config"]     # horizon=12, margin=0.30, accept=0.50, budget=20.0

# Payload pelanggan baru (19 fitur mentah)
new_customer = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 4, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.00, "TotalCharges": 340.00,
}])

raw_prob = pipeline.predict_proba(new_customer)[:, 1]
prob = float(calibrator.predict(raw_prob)[0] if calibrator is not None else raw_prob[0])
is_churn_risk = prob >= threshold

print(f"Probabilitas Churn: {prob * 100:.1f}%")
print(f"Target Retensi (tau*={threshold:.2f}): {'Ya' if is_churn_risk else 'Tidak'}")
```

*Untuk serving tervalidasi dengan `MarginCLV`, `ExpectedLoss`, dan `customer_break_even_threshold`, gunakan [`InferenceService`](src/services/inference_service.py).*

---

## 8. Phase 2: Agentic AI Intelligent Retention Platform

Fase 2 menghubungkan pipeline prediktif ke aplikasi web multi-halaman Streamlit dengan standar modern (`st.navigation`, `@st.cache_data`, `@st.cache_resource`, `@st.fragment`, `st.session_state`, Parquet):

### Fitur Utama:
1. **Single Customer Profiler (`pages/1_profiler.py`):**
   * Auto-sinkronisasi input dependensi layanan (`PhoneService`/`MultipleLines`, `InternetService`/6 add-ons) agar selalu lolos validasi lintas-kolom `CustomerProfile`.
   * KPI risiko real-time vs ambang dinamis $\tau^* = 0.18$, menampilkan `MarginCLV`, *Margin-Adjusted Expected Loss*, dan `customer_break_even_threshold`.
   * Agregasi **TreeSHAP Parent-Feature** dengan nilai asli dan narasi Bahasa Indonesia yang sadar nilai & arah.
   * **What-If Counterfactual Sandbox** (`@st.fragment`) dengan estimasi biaya perk dinamis (`<= $20.00`), menonaktifkan add-on internet ketika `InternetService == "No"`, serta disclaimer *observational counterfactual proxy*.
   * **FR-7 Export Retention Brief:** tombol unduh ringkasan retensi siap pakai dalam format Markdown (`.md`).
2. **Agentic AI Retention Copilot (`src/services/agent_service.py`):**
   * **Active Multi-Provider Ladder:** Google Gemini (`gemini-2.5-flash-lite` → `gemini-2.5-flash` → `gemini-flash-latest`) dengan failover otomatis ke OpenRouter (`openrouter/free`, lalu `google/gemma-4-31b-it:free`, `google/gemma-4-26b-a4b-it:free`).
   * **Keamanan & Privasi:** isolasi API key per sesi/instance (**nol mutasi `os.environ`**), penyamaran PII `CUST-ANON-<SHA256[:6].upper()>` sebelum dikirim ke LLM, serta validasi `RetentionPlan` (larangan kata `"churn"` / `"berhenti berlangganan"` pada `outreach_script`, anggaran `$0.00–$20.00`, `is_observational_proxy=True`, `selected_perk_id`).
   * **Programmatic `@agent.output_validator`:** memakai `ModelRetry` tanpa *silent clamping* — menolak migrasi/downgrade kontrak pada pelanggan berkontrak 1/2 tahun, menolak add-on internet pada `InternetService="No"`, serta mewajibkan grounding hasil tool `simulate_churn_impact` (`±0.02`) dan `calculate_retention_roi` (`±$2.00`) untuk paket berbayar pada pelanggan berisiko.
3. **Exhaustive ROI Optimizer Fallback (`src/services/fallback_engine.py`):**
   * Saat API key kosong, offline, atau terkena rate limit, `HeuristicRetentionEngine` mengevaluasi seluruh opsi layak secara menyeluruh dan memilih paket dengan net profit **strictly `> $0.00`** tertinggi (tie-break berdasarkan jumlah kecocokan parent feature SHAP); jika tidak ada yang menguntungkan atau pelanggan tidak berisiko, memilih `PERK-LOYALTY-VIP` (`$0.00`).
4. **Batch Work Queue (`pages/2_batch_queue.py`):**
   * Memuat sampel lokal dari `data/telco_churn.parquet` (fallback CSV) dan memvalidasi unggahan via `validate_batch_dataframe`.
   * Mengurutkan prioritas berdasarkan **Margin-Adjusted Expected Loss** dengan 4 tier aktif (`P1 - Kritis (High Value)`, `P2 - Prioritas Tinggi`, `P3 - Waspada (Intervene)`, `P4 - Monitoring Rutin`).
   * Mendukung seleksi baris tabel dan **drill-down** langsung ke `pages/1_profiler.py`.
5. **Live Model Governance & Monitoring (`pages/3_governance.py`):**
   * Membaca data nyata dari `models/model_governance_report.json` melalui [`GovernanceService`](src/services/governance_service.py) (nol rumus sintetis).
   * Menampilkan kurva Net Profit vs Recall (toggle Holdout/OOF), kurva ROC, Reliability Diagram kalibrasi 10-bin, Top 12 Global Aggregated SHAP, kebijakan unit economics, serta **Data Drift Monitor (PSI)** aktual untuk dataset batch yang dimuat (`LOW_DRIFT` `<0.10`, `MODERATE_DRIFT` `<0.25`, `HIGH_DRIFT` `>=0.25`).

### Menjalankan Aplikasi Web (Streamlit):
```bash
# Menggunakan uv (Rekomendasi - Cepat & Terisolasi)
uv run streamlit run app.py

# Atau menggunakan virtual environment aktif (Linux/macOS)
source .venv/bin/activate
streamlit run app.py
```

### Konfigurasi API Key (Opsional untuk AI Copilot):
Aplikasi tetap 100% fungsional menggunakan `HeuristicRetentionEngine` tanpa API Key. Untuk mengaktifkan mode LLM Copilot:
* **Lokal:** Salin `.env.example` ke `.env` lalu isi `GEMINI_API_KEY` (atau `OPENROUTER_API_KEY`). Nilai default `OPTIMAL_THRESHOLD=0.18` dan unit economics sudah sinkron dengan artefak `v2.2`.
* **Streamlit Community Cloud:** Tambahkan `GEMINI_API_KEY = "kunci_anda"` pada **App Settings > Secrets**.
* **Via Antarmuka Web:** Masukkan kunci pada expander konfigurasi API key di sidebar (tersimpan terisolasi di sesi instance, tidak menulis ke `os.environ`).

### Menjalankan Automated Test Suite:
```bash
# Menjalankan seluruh automated pytest suite
uv run pytest -v
```
