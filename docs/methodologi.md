# Dokumentasi Metodologi & Spesifikasi Teknis: Telco Customer Churn Pipeline

Dokumen ini menjelaskan secara komprehensif alur kerja analitik, arsitektur pipeline kanonis (`src/train.py`), kamus data dan variabel, protokol pencegahan *data leakage*, audit fitur dan kalibrasi probabilitas, serta metodologi evaluasi teknis dan *unified unit economics* pada proyek **Telco Customer Churn Classification (`v2.2`)**.

---

## 1. Ringkasan Eksekutif & Tujuan Proyek

*Customer Churn* (perpindahan pelanggan ke kompetitor) merupakan risiko finansial utama bagi penyedia jasa telekomunikasi. Tujuan utama dari pipeline machine learning ini adalah:
1. **Prediktif & Terkalibrasi**: Membangun model probabilistik LightGBM yang mengidentifikasi pelanggan berisiko churn secara andal sekaligus diaudit kalibrasi probabilitasnya (*Brier Score*, *Log-Loss*, dan *ECE*).
2. **Bebas Kebocoran Data (*Zero Data Leakage*)**: Menerapkan arsitektur `sklearn.pipeline.Pipeline` yang mengenkapsulasi seluruh langkah rekayasa fitur dan pra-pemrosesan data secara terisolasi, diproduksi melalui satu skrip kanonis (`uv run python -m src.train`).
3. **Penyelarasan Bisnis & Finansial**: Mengganti ambang batas default (`0.50`) yang arbitrer dengan *margin-adjusted profit-driven threshold optimization* (`src/services/economics.py`), mencakup ambang global OOF ($\tau^* = 0.18$) dan *customer-specific EV break-even thresholding*.
4. **Keterjelasan Model (*Explainable AI*) & Pemantauan Drift**: Menyediakan atribusi global dan lokal berbasis **aggregated parent-feature TreeSHAP** (53 kolom ter-encode → 23 fitur induk) serta pemantauan pergeseran distribusi menggunakan **Population Stability Index (PSI)**.

---

## 2. Alur Kerja End-to-End (Workflow Architecture)

Proses pemodelan dieksekusi secara deterministik (`random_state=42`) melalui `uv run python -m src.train`:

```mermaid
flowchart TD
    A["Raw Ingestion: data/WA_Fn-UseC_-Telco-Customer-Churn.csv"] --> B["Stateless Cleaning: Coerce TotalCharges blanks -> NaN, Map Churn 0/1"]
    B --> B2["Export Clean Dataset: data/telco_churn.parquet"]
    B2 --> C["Stratified Split: 80% Train (5,634), 20% Holdout Test (1,409)"]

    subgraph Pipeline ["Encapsulated Pipeline (src/train.py — Fit hanya pada Train Set)"]
        D["fe: TelcoFeatureEngineer() (src/transformers.py)"]
        E["preprocessor: ColumnTransformer (SimpleImputer median + OneHotEncoder drop=None, no StandardScaler)"]
        F["classifier: LightGBM Classifier (unwrapped)"]
    end

    C -->|Train Set| D
    D --> E
    E --> F

    F --> G["5-Fold CV Feature Ablation: full vs pruned (Winner: full)"]
    G --> H["Optuna TPE Tuning: 25 Trials, 5-Fold Stratified CV ROC-AUC (0.8501)"]
    H --> I["Inner 5-Fold OOF Calibration Audit: Raw vs Platt vs Isotonic (Selected: none)"]
    I --> J["Learning Curve Diagnostics: Bias vs Variance (gap 0.0178 @ n=4,507)"]
    J --> K["OOF Profit Threshold Optimization: Unified Unit Economics (tau* = 0.18)"]
    K --> L["Global Aggregated TreeSHAP (23 Parent Features) + PSI Baselines"]
    L --> M["Synchronous Export: telco_churn_lgbm_pipeline.joblib + model_governance_report.json"]
    C -->|Unseen Holdout| N["Final Audit: ROC-AUC 0.8466, PR-AUC 0.6618, Brier 0.1352, ECE 0.0248"]
    M --> N
```

---

## 3. Deskripsi Data & Kamus Variabel

### 3.1 Metadata Dataset Mentah & Parquet Bersih
* **Sumber Data**: IBM Cognos Analytics / Kaggle Telco Customer Churn Dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`).
* **Artefak Bersih Lokal**: `data/telco_churn.parquet` (PyArrow, `7,043 × 21`, tetap mempertahankan `customerID` untuk pelacakan operasional batch dan `Churn` bertipe integer `0`/`1`).
* **Distribusi Target (`Churn`)**:
  * Kelas 0 (`No` - Bertahan): `5,174` baris (**`73.46%`**)
  * Kelas 1 (`Yes` - Churn): `1,869` baris (**`26.54%`**)
  * Kondisi: *Moderate class imbalance* (~1:2.77).

### 3.2 Pembersihan Data Awal (*Stateless Cleaning*)
1. `customerID`: Dibuang saat pelatihan model karena merupakan pengenal alfanumerik tanpa nilai prediktif, namun tetap dipertahankan di `data/telco_churn.parquet` untuk kebutuhan antrean kerja batch.
2. `TotalCharges`: Mengandung `11` observasi string spasi kosong (`" "`) untuk pelanggan dengan `tenure = 0`. Dikonversi secara eksplisit ke numerik (`float64`) dengan mengganti spasi kosong menjadi `np.nan` — dibiarkan kosong agar ditangani secara aman oleh `TelcoFeatureEngineer` (fallback ke `MonthlyCharges` untuk `AverageMonthlyCost`) dan `SimpleImputer(strategy='median')` di dalam pipeline tanpa kebocoran data.

### 3.3 Kamus Variabel Asli (19 Fitur + Target)

| Nama Variabel | Tipe Data Awal | Deskripsi Teknis | Rentang Nilai / Kategori |
| :--- | :--- | :--- | :--- |
| **`gender`** | Kategorikal | Jenis kelamin pelanggan | `Male`, `Female` |
| **`SeniorCitizen`** | Biner (0/1) | Indikator pelanggan berusia lanjut (`≥65` tahun) | `0` (Tidak), `1` (Ya) |
| **`Partner`** | Kategorikal | Status kepemilikan pasangan | `Yes`, `No` |
| **`Dependents`** | Kategorikal | Status kepemilikan tanggungan | `Yes`, `No` |
| **`tenure`** | Numerik (Integer) | Lama berlangganan dalam bulan | `0` – `72` bulan |
| **`PhoneService`** | Kategorikal | Langganan telepon rumah | `Yes`, `No` |
| **`MultipleLines`** | Kategorikal | Multi-saluran telepon | `Yes`, `No`, `No phone service` |
| **`InternetService`** | Kategorikal | Jenis koneksi internet | `DSL`, `Fiber optic`, `No` |
| **`OnlineSecurity`** | Kategorikal | Proteksi keamanan siber | `Yes`, `No`, `No internet service` |
| **`OnlineBackup`** | Kategorikal | Pencadangan data online | `Yes`, `No`, `No internet service` |
| **`DeviceProtection`** | Kategorikal | Proteksi kerusakan perangkat | `Yes`, `No`, `No internet service` |
| **`TechSupport`** | Kategorikal | Dukungan teknis prioritas | `Yes`, `No`, `No internet service` |
| **`StreamingTV`** | Kategorikal | Streaming siaran televisi | `Yes`, `No`, `No internet service` |
| **`StreamingMovies`** | Kategorikal | Streaming film | `Yes`, `No`, `No internet service` |
| **`Contract`** | Kategorikal | Skema komitmen kontrak | `Month-to-month`, `One year`, `Two year` |
| **`PaperlessBilling`** | Kategorikal | Pilihan tagihan digital | `Yes`, `No` |
| **`PaymentMethod`** | Kategorikal | Metode pembayaran bulanan | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| **`MonthlyCharges`** | Numerik (Float) | Tagihan pelanggan per bulan | `$18.25` – `$118.75` |
| **`TotalCharges`** | Numerik (Float) | Akumulasi total pembayaran selama berlangganan | `$18.80` – `$8,684.80` (11 `NaN`) |
| **`Churn`** *(Target)* | Biner (`0`/`1`) | Status pemutusan layanan (`Yes` → `1`, `No` → `0`) | `0`, `1` |

### 3.4 Kamus Variabel Rekayasa Fitur ([`TelcoFeatureEngineer`](../src/transformers.py))

| Nama Variabel Baru | Formula Matematis | Rasionalisasi & Perilaku Empiris |
| :--- | :--- | :--- |
| **`TotalServices`** | $\sum_{i=1}^{8} \mathbb{I}(\text{Service}_i == \text{'Yes'})$ | Menghitung total layanan aktif dari 8 kolom (`PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`). Churn empiris: `43.8%` pada `0` layanan vs `10.0%` pada `7–8` layanan. Global SHAP Rank **#22** (`0.0027`). |
| **`AverageMonthlyCost`** | $\frac{\text{TotalCharges}}{\max(\text{tenure}, 1)}$ *(fillna `MonthlyCharges`)* | Pengeluaran rata-rata historis per bulan. Menempati **Global SHAP Rank #9** (`0.0922`) di antara 23 fitur induk. |
| **`MonthlyChargesRatio`** | $\frac{\text{MonthlyCharges}}{\max(\text{AverageMonthlyCost}, 1)}$ | Mendeteksi lonjakan tagihan relatif (*price shock*). Berpusat di sekitar `1.00` (korelasi linier terhadap churn `+0.0117`). Global SHAP Rank **#14** (`0.0334`). |
| **`TenureGroup`** | `pd.cut(tenure, bins=[-1, 12, 24, 48, 100])` | Kohort masa berlangganan: `New` (`0–12`), `Growing` (`13–24`), `Mature` (`25–48`), `Loyal` (`49–72`). Global SHAP Rank **#18** (`0.0109`). |

---

## 4. Pra-Pemrosesan & Partisi Data (*Data Audit Protocol*)

### 4.1 Pemisahan Data Terisolasi (*Train-Test Split*)
* Data dipartisi sebelum transformer apa pun melakukan `fit`:
  * **Training Set:** `80%` (`5,634` observasi)
  * **Holdout Test Set:** `20%` (`1,409` observasi)
  * **Stratifikasi:** `train_test_split(..., stratify=y, test_size=0.20, random_state=42)` menjaga proporsi churn tepat **`26.54%`** pada kedua split.

### 4.2 Skema Transformasi Fitur (`ColumnTransformer`)
Nama langkah pipeline terstandardisasi: `('fe', 'preprocessor', 'classifier')`. Sebanyak 23 fitur induk diproses ke dalam **53 kolom ter-encode**:
1. **Fitur Numerik (`6` fitur)**: `tenure`, `MonthlyCharges`, `TotalCharges`, `TotalServices`, `AverageMonthlyCost`, `MonthlyChargesRatio`.
   * Transformasi: `Pipeline([('imputer', SimpleImputer(strategy='median'))])` — **tanpa `StandardScaler`**.
   * *Alasan:* LightGBM berbasis pohon keputusan (*split-invariant* terhadap transformasi monotonik). Menghapus `StandardScaler` mengurangi kompleksitas transformasi dan memastikan tidak ada kebingungan skala z-score saat inspeksi nilai fitur asli di XAI.
2. **Fitur Kategorikal (`17` fitur)**: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `TenureGroup`.
   * Transformasi: `OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore')`.
   * *Alasan:* Menggunakan `drop=None` menghindari bias kategori referensi implisit sehingga setiap kategori memiliki kolom biner eksplisit dan agregasi TreeSHAP ke 23 fitur induk bersifat simetris serta akurat (`mean_abs_sum_per_sample`).

---

## 5. Metodologi Eksperimen & Pemilihan Model

### 5.1 Benchmark Historis AutoML (PyCaret 10-Fold CV)
Sebagai konteks eksplorasi awal pada [telco_churn_pycaret_baseline.ipynb](../notebooks/telco_churn_pycaret_baseline.ipynb) (output tabel PyCaret 10-Fold CV):

| Peringkat | Algoritma | Accuracy | ROC-AUC | Recall (Weighted) | Precision (Weighted) | F1 (Weighted) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Gradient Boosting Classifier | 0.8020 | 0.8471 | 0.8020 | 0.7926 | 0.7942 |
| 2 | Ada Boost Classifier | 0.8010 | 0.8462 | 0.8010 | 0.7926 | 0.7940 |
| 3 | CatBoost Classifier | 0.8022 | 0.8457 | 0.8022 | 0.7926 | 0.7935 |
| 4 | Logistic Regression | 0.8028 | 0.8452 | 0.8028 | 0.7952 | 0.7970 |
| 5 | Light Gradient Boosting Machine | 0.7947 | 0.8399 | 0.7947 | 0.7857 | 0.7878 |
| 6 | Ridge Classifier | 0.8008 | 0.8374 | 0.8008 | 0.7911 | 0.7924 |
| 7 | Linear Discriminant Analysis | 0.7994 | 0.8374 | 0.7994 | 0.7928 | 0.7946 |
| 8 | Random Forest Classifier | 0.7915 | 0.8264 | 0.7915 | 0.7798 | 0.7815 |

*Catatan Pemilihan Algoritma:* Meskipun tuning AutoML GBC mencapai AUC `~0.8509` pada notebook eksplorasi, model produksi akhir menggunakan **unwrapped LightGBM Classifier** di dalam pipeline `src/train.py` karena: (1) kompatibilitas penuh dengan `shap.TreeExplainer` untuk atribusi arah & magnitudo log-odds, (2) efisiensi training histogram-based pada CPU untuk tuning Optuna dan evaluasi CV, serta (3) kontrol penuh terhadap audit kalibrasi dan kebijakan EV tanpa *wrapper* PyCaret.

### 5.2 Ablasi Set Fitur (5-Fold Stratified CV pada `X_train`)
Membandingkan seluruh fitur (`full`) terhadap versi terpangkas (`pruned`, mengecualikan `TotalCharges` dan `TenureGroup`):

| Set Fitur | Fitur Numerik | Fitur Kategorikal | Mean CV ROC-AUC | OOF ROC-AUC | Brier Score | Log-Loss | Keputusan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`full`** | 6 | 17 | **0.8370** (`±0.0092`) | **0.8364** | **0.1410** (`0.140978`) | **0.4355** | **Winner** |
| `pruned` | 5 | 16 | 0.8357 (`±0.0068`) | 0.8352 | 0.1412 (`0.141197`) | 0.4379 | Ditolak |

*Aturan seleksi:* pilih `pruned` jika `mean_roc_auc(full) - mean_roc_auc(pruned) <= 0.002` **dan** `brier(pruned) <= brier(full)`. Karena penurunan AUC adalah `0.001275` tetapi Brier `pruned` sedikit lebih buruk (`+0.000219`), set **`full`** (53 kolom ter-encode) terpilih.

### 5.3 Optimasi Hyperparameter Bayesian (Optuna TPE, 25 Trials)
Dilakukan optimasi menggunakan `optuna.samplers.TPESampler(seed=42)` sebanyak **25 trial** (batas waktu 180 detik) dengan objektif **5-Fold Stratified CV ROC-AUC**:

```python
params = {
    "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=20),
    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
    "max_depth": trial.suggest_int("max_depth", 3, 7),
    "num_leaves": trial.suggest_int("num_leaves", 15, 63),
    "min_child_samples": trial.suggest_int("min_child_samples", 15, 50),
    "subsample": trial.suggest_float("subsample", 0.65, 0.95),
    "subsample_freq": 1,
    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
    "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
    "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
}
```

**Hasil Terbaik:** **`CV ROC-AUC = 0.8501`** (`0.850087`) dengan parameter:
`n_estimators=140`, `learning_rate=0.0333`, `max_depth=3`, `num_leaves=16`, `min_child_samples=15`, `subsample=0.6651`, `subsample_freq=1`, `colsample_bytree=0.8593`, `reg_alpha=0.3760`, `reg_lambda=4.4033`.

### 5.4 Audit Kalibrasi Probabilitas (Inner 5-Fold CV pada OOF)
Untuk menghindari optimisme evaluasi dalam-sampel, probabilitas raw Out-Of-Fold (`X_train`) diaudit dengan inner 5-fold `StratifiedKFold` melawan `PlattCalibrator` (regresi logistik pada log-odds) dan `IsotonicRegression`:

| Metode | Brier Score (OOF) | Log-Loss (OOF) | ECE 10-bin (OOF) | Selisih Brier vs Raw |
| :--- | :---: | :---: | :---: | :---: |
| **Raw LightGBM** | **0.133638** | 0.412022 | 0.009958 | `0.000000` |
| Platt Scaling | 0.133730 | 0.411939 | 0.010739 | `-0.000092` |
| Isotonic Regression | 0.134320 | 0.416090 | 0.009741 | `-0.000682` |

*Aturan seleksi:* persist kalibrator hanya jika peningkatan Brier OOF atas raw **`> 0.001`**. Karena tidak ada kandidat yang melampaui ambang perbaikan tersebut, sistem memilih **`calibration_method: "none"`** (`calibrator: None`).

---

## 6. Diagnostik Model, Unit Economics & Validasi Empiris

### 6.1 Analisis Kurva Pembelajaran (*Learning Curve Diagnostics*)
Diuji pada 6 ukuran sampel latih dengan 5-fold CV ROC-AUC:

| Ukuran Train (`n`) | Train ROC-AUC (±std) | Validation ROC-AUC (±std) | Generalization Gap |
| :---: | :---: | :---: | :---: |
| 676 | 0.9177 (±0.0027) | 0.8413 (±0.0107) | 0.0764 |
| 1,442 | 0.8986 (±0.0037) | 0.8443 (±0.0131) | 0.0544 |
| 2,208 | 0.8892 (±0.0033) | 0.8459 (±0.0114) | 0.0434 |
| 2,974 | 0.8829 (±0.0028) | 0.8480 (±0.0115) | 0.0349 |
| 3,740 | 0.8765 (±0.0024) | 0.8491 (±0.0123) | 0.0274 |
| **4,507** | **0.8679 (±0.0025)** | **0.8502 (±0.0120)** | **0.0178** |

Konvergensi train dan validasi dengan *gap* akhir hanya **`0.0178`** menunjukkan regularisasi (`max_depth=3`, `reg_lambda=4.4033`) efektif mencegah overfitting.

### 6.2 Evaluasi Holdout Test Set (`n = 1,409`)

| Metrik Evaluasi | Nilai Holdout (Raw = Calibrated) |
| :--- | :---: |
| **ROC-AUC** | **`0.8466`** (`0.846568`) |
| **PR-AUC (Average Precision)** | **`0.6618`** (`0.661767`) |
| **Brier Score** | **`0.13517`** (`0.135168`) |
| **Log-Loss** | **`0.41547`** (`0.415473`) |
| **ECE (10 bins)** | **`0.02481`** (`0.024805`) |
| **F1-Score pada $\tau^* = 0.18$** | **`0.5941`** (`0.59415`) |

*Reliability diagram di `model_governance_report.json` mencatat 9 bin non-kosong yang selaras erat dengan garis diagonal kalibrasi ideal.*

### 6.3 Unified Unit Economics & Optimasi Ambang Batas

Seluruh kalkulasi finansial terpusat di [`src/services/economics.py`](../src/services/economics.py) dengan `UnitEconomicsConfig`:
* `horizon_months = 12`
* `gross_margin_rate = 0.30`
* `acceptance_rate = 0.50`
* `max_incentive_budget_usd = $20.00`
* `default_intervention_cost_usd = $20.00`

> **Caveat Asumsi & Kausalitas:** Parameter di atas adalah *asumsi skenario bisnis* (bukan kolom observasional IBM Telco). Penurunan probabilitas pada simulasi What-If (`simulate_churn_impact`) adalah **observational counterfactual proxy** (*upper-bound directional signal*), bukan estimasi efek kausal eksperimen A/B.

#### Formula Matematika:
$$\text{MarginCLV}_i = \text{MonthlyCharges}_i \times \text{horizon\_months} \times \text{gross\_margin\_rate}$$
$$\text{ExpectedLoss}_i = P(\text{churn}_i) \times \text{MarginCLV}_i$$
$$\tau_i^{\text{break-even}} = \operatorname{clip}\!\left(\frac{C}{\text{acceptance\_rate} \times \text{MarginCLV}_i},\, 0,\, 1\right)$$
$$\text{NetProfit}(\pi) = \sum_{i \in \text{TP}(\pi)} \left(\text{acceptance\_rate} \times \text{MarginCLV}_i\right) - \left(\text{TP}(\pi) + \text{FP}(\pi)\right) \times C$$

#### Hasil Optimasi Out-Of-Fold (`X_train`, `n = 5,634`):
* Ambang batas global optimal: **$\tau^* = 0.18$** (OOF Net Profit **`$124,652.28`**, Biaya `$57,300.00`, Saved Margin `$181,952.28`, ROI `3.18x`, Intervensi `2,865` / `50.9%`, Recall `88.4%`, Precision `46.1%`, F1 `0.6060`).

#### Evaluasi Kebijakan Portofolio pada Holdout (`n = 1,409`, 374 churner aktual):

| Kebijakan | Threshold | Net Profit | Total Cost | Saved Margin | ROI Multiple | Intervened | TP / FP / FN / TN | Recall | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Intervention | N/A | $0.00 | $0.00 | $0.00 | 0.00x | 0 | 0 / 0 / 374 / 1,035 | 0.0% | 0.0% | 0.0000 |
| Default `0.50` | 0.50 | $20,978.64 | $5,760.00 | $26,738.64 | 4.64x | 288 | 193 / 95 / 181 / 940 | 51.6% | 67.0% | 0.5831 |
| **Optimal Global** | **0.18** | **$29,044.35** | **$14,400.00** | **$43,444.35** | **3.02x** | **720** | **325 / 395 / 49 / 640** | **86.9%** | **45.1%** | **0.5941** |
| **Customer-Specific EV** | **Mean 0.2447** | **$30,062.45** | **$14,020.00** | **$44,082.45** | **3.14x** | **701** | **314 / 387 / 60 / 648** | **84.0%** | **44.8%** | **0.5842** |

*Mengapa Customer-Specific EV mengungguli Global $\tau^* = 0.18$?* Global $\tau^*$ memaksa setiap pelanggan mengikuti satu ambang batas, sementara kebijakan EV personal menaikkan ambang pada pelanggan bertagihan rendah (mis. `$20/bln` → $\tau_i = 0.5556$) dan menurunkan ambang pada pelanggan bertagihan tinggi (mis. `$100/bln` → $\tau_i = 0.1111$), menghasilkan **`+$1,018.10`** net profit lebih tinggi dibandingkan global `0.18` dengan biaya intervensi `$380.00` lebih rendah.

### 6.4 Interpretasi Model Berbasis Aggregated TreeSHAP
Menggunakan metode `mean_abs_sum_per_sample` pada seluruh `1,409` sampel holdout (menjumlahkan nilai SHAP kolom One-Hot ke fitur induk secara eksak):

| Rank | Fitur Induk | Mean \|SHAP\| | Kolom Ter-encode |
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
| 11 | `TotalCharges` | 0.0620 | 1 |
| 12 | `OnlineBackup` | 0.0506 | 3 |

*Catatan Serving:* [`SHAPService`](../src/services/shap_service.py) mengekstrak nilai fitur asli (tidak diskalakan) dari `X_fe`, mencakup seluruh 23 fitur induk, serta menghasilkan narasi Bahasa Indonesia yang sadar nilai **dan** arah SHAP. Apabila kalibrator eksternal suatu saat diaktifkan, nilai SHAP merepresentasikan ruang *log-odds margin* model LightGBM yang mendasarinya.

### 6.5 Pemantauan Drift Data (Population Stability Index / PSI)
[`GovernanceService.compute_psi_drift`](../src/services/governance_service.py) membandingkan batch operasional terhadap `baseline_distributions` (`X_train`) untuk 6 fitur inti (`tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, `PaymentMethod`) menggunakan penghalusan `eps = 1e-4`:
$$\text{PSI} = \sum_b (A_b - E_b) \ln\!\left(\frac{A_b}{E_b}\right)$$
* `PSI < 0.10`: **`LOW_DRIFT`**
* `0.10 <= PSI < 0.25`: **`MODERATE_DRIFT`**
* `PSI >= 0.25`: **`HIGH_DRIFT`**

---

## 7. Struktur Artefak & Kesiapan Produksi

Dihasilkan secara sinkron oleh `uv run python -m src.train`:
1. **`data/telco_churn.parquet`**: Dataset bersih (`7,043 × 21`, PyArrow) untuk pemuatan cepat di aplikasi Streamlit.
2. **`models/telco_churn_lgbm_pipeline.joblib`**: Dictionary bundle siap produksi berisi:
   * `"pipeline"`: `Pipeline([('fe', TelcoFeatureEngineer()), ('preprocessor', ColumnTransformer(...)), ('classifier', LGBMClassifier(...))])`
   * `"calibrator"`: `None` (atau objek `PlattCalibrator` / `IsotonicRegression` jika lolos audit di pelatihan ulang mendatang)
   * `"optimal_threshold"`: `0.18`
   * `"economics_config"`: `{horizon_months: 12, gross_margin_rate: 0.3, acceptance_rate: 0.5, max_incentive_budget_usd: 20.0, default_intervention_cost_usd: 20.0}`
   * `"metadata"`: versi `v2.2`, parameter terbaik Optuna, metrik OOF/holdout, timestamp UTC, `degenerate_flags: []`.
3. **`models/model_governance_report.json`**: Laporan JSON ketat (tanpa `NaN`/`Inf`) berisi `metadata`, `economics_config`, `metrics`, `feature_ablation`, `calibration_audit`, `learning_curve`, `threshold_curves` (`oof` & `holdout`, 86 titik masing-masing), `policies`, `confusion_matrices`, `roc_curve` (60 titik), `reliability_curve` (9 bin aktif), `global_shap` (23 fitur induk), dan `baseline_distributions` (6 fitur PSI).
