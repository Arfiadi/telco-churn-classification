"""
Explainability (XAI) Service for Telco Churn Platform.
Calculates exact parent-feature local attributions via TreeSHAP on LightGBM
and generates value- and direction-aware business insights.
"""

from typing import Any, Optional, Union
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.services.inference_service import InferenceService, get_inference_service
from src.services.schemas import CustomerDiagnostic, CustomerProfile, SHAPFactor


def _safe_float(value: Any) -> Optional[float]:
    """Converts a value to a finite float, returning None if missing or invalid."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        parsed = float(value)
        if not np.isfinite(parsed):
            return None
        return parsed
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    """Converts a value to an int via rounding, returning None if missing or invalid."""
    parsed = _safe_float(value)
    if parsed is None:
        return None
    return int(round(parsed))


# Exact (value, is_risk) Indonesian business explanation lookup for categorical parent features.
_CATEGORICAL_EXPLANATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "Contract": {
        "Month-to-month": (
            "Kontrak bulanan (Month-to-month) tanpa komitmen jangka panjang mempermudah perpindahan ke kompetitor.",
            "Meski berstatus kontrak bulanan (Month-to-month), interaksi dengan profil pelanggan ini justru menekan risiko perpindahan.",
        ),
        "One year": (
            "Kontrak 1 tahun memberi hambatan berpindah moderat, namun siklus evaluasinya tetap berkontribusi pada risiko di profil ini.",
            "Komitmen kontrak 1 tahun memberikan hambatan berpindah yang moderat dan memperkuat stabilitas retensi.",
        ),
        "Two year": (
            "Meski terikat kontrak 2 tahun, interaksi faktor profil lain memunculkan sinyal risiko pada siklus evaluasi kontrak.",
            "Komitmen kontrak 2 tahun menjadi jangkar protektif yang sangat kuat dalam menahan risiko berpindah.",
        ),
    },
    "TechSupport": {
        "Yes": (
            "Meski layanan Tech Support aktif, profil pelanggan ini tetap menunjukkan sinyal risiko relatif terkait kebutuhan dukungan teknis.",
            "Layanan Tech Support aktif memberikan rasa aman dan dukungan teknis yang memperkuat retensi pelanggan.",
        ),
        "No": (
            "Tidak berlangganan layanan Tech Support meningkatkan friksi saat pelanggan mengalami kendala teknis.",
            "Meski tidak berlangganan Tech Support, ketiadaan layanan ini tidak menjadi pemicu risiko pada profil pelanggan ini.",
        ),
        "No internet service": (
            "Pelanggan tidak menggunakan layanan internet sehingga tidak memiliki Tech Support internet, membatasi keterikatan ekosistem layanan.",
            "Pelanggan hanya menggunakan layanan telepon tanpa internet, dengan profil risiko lebih rendah terhadap kendala dukungan teknis.",
        ),
    },
    "OnlineSecurity": {
        "Yes": (
            "Meski perlindungan Online Security aktif, kombinasi faktor lain pada profil ini masih menyumbang risiko relatif.",
            "Perlindungan Online Security aktif menciptakan ketergantungan layanan yang memperkuat retensi pelanggan.",
        ),
        "No": (
            "Tanpa perlindungan Online Security, pelanggan memiliki hambatan berpindah (switching barrier) yang rendah.",
            "Meski tanpa Online Security, faktor ini tidak meningkatkan risiko berpindah pada profil pelanggan ini.",
        ),
        "No internet service": (
            "Pelanggan tidak menggunakan layanan internet sehingga tidak memiliki proteksi Online Security dalam bundel layanan.",
            "Ketiadaan layanan internet (sekaligus Online Security) selaras dengan segmen telepon dasar yang lebih stabil.",
        ),
    },
    "OnlineBackup": {
        "Yes": (
            "Meski layanan Online Backup aktif, interaksi fitur lain pada profil ini masih memunculkan risiko relatif.",
            "Layanan Online Backup aktif menciptakan ketergantungan data yang memperkuat retensi pelanggan.",
        ),
        "No": (
            "Tanpa layanan Online Backup, pelanggan tidak memiliki data terikat yang menghambat perpindahan ke provider lain.",
            "Meski tidak menggunakan Online Backup, ketiadaannya tidak menjadi pemicu risiko pada profil pelanggan ini.",
        ),
        "No internet service": (
            "Pelanggan tidak menggunakan layanan internet sehingga tidak memiliki fitur penyimpanan Online Backup.",
            "Segmen tanpa internet (dan tanpa Online Backup) cenderung memiliki pola penggunaan telepon yang lebih stabil.",
        ),
    },
    "DeviceProtection": {
        "Yes": (
            "Meski proteksi perangkat aktif, faktor lain dalam profil pelanggan ini masih menimbulkan tekanan risiko relatif.",
            "Proteksi perangkat aktif memberikan rasa aman dan menambah alasan pelanggan untuk tetap berlangganan.",
        ),
        "No": (
            "Tidak berlangganan proteksi perangkat mengurangi nilai tambah yang dirasakan dan memperlemah ikatan layanan.",
            "Meski tanpa proteksi perangkat, ketiadaannya tidak mendorong peningkatan risiko pada segmen ini.",
        ),
        "No internet service": (
            "Pelanggan tidak memiliki layanan internet sehingga tidak tercakup dalam layanan proteksi perangkat.",
            "Tanpa layanan internet dan proteksi perangkat, segmen telepon dasar ini cenderung stabil.",
        ),
    },
    "StreamingTV": {
        "Yes": (
            "Meski berlangganan Streaming TV, ekspektasi kualitas atau total biaya hiburan tetap menyumbang sinyal risiko relatif.",
            "Layanan Streaming TV aktif memperkaya ekosistem hiburan yang meningkatkan hambatan berpindah.",
        ),
        "No": (
            "Tanpa layanan Streaming TV, pelanggan memiliki lebih sedikit insentif non-konektivitas untuk bertahan.",
            "Meski tanpa Streaming TV, profil penggunaan pelanggan ini tetap stabil dan tidak terdorong berpindah.",
        ),
        "No internet service": (
            "Pelanggan tidak menggunakan layanan internet sehingga tidak memiliki keterikatan layanan Streaming TV.",
            "Ketiadaan internet dan Streaming TV mencerminkan kebutuhan layanan dasar yang cenderung stabil.",
        ),
    },
    "StreamingMovies": {
        "Yes": (
            "Meski berlangganan Streaming Movies, sensitivitas harga atau kualitas tayangan masih menyumbang risiko relatif.",
            "Layanan Streaming Movies aktif memperkaya bundling hiburan yang membantu menahan pelanggan.",
        ),
        "No": (
            "Tanpa layanan Streaming Movies, variasi layanan pelanggan terbatas sehingga daya ikat ekosistem lebih lemah.",
            "Meski tanpa Streaming Movies, ketiadaan fitur hiburan ini tidak memperburuk risiko berpindah pada profil ini.",
        ),
        "No internet service": (
            "Pelanggan tidak menggunakan layanan internet sehingga tidak memiliki keterikatan layanan Streaming Movies.",
            "Segmen tanpa internet dan Streaming Movies cenderung menggunakan layanan dasar secara stabil.",
        ),
    },
    "InternetService": {
        "Fiber optic": (
            "Layanan Fiber optic memiliki biaya premium dan ekspektasi performa tinggi sehingga sensitif terhadap kepuasan layanan.",
            "Layanan Fiber optic berkualitas tinggi selaras dengan kebutuhan pelanggan ini dan mendukung retensi.",
        ),
        "DSL": (
            "Meski menggunakan DSL, profil pelanggan ini tetap menunjukkan sinyal risiko relatif terkait kinerja atau nilai layanan.",
            "Layanan DSL dengan biaya lebih terjangkau cenderung memiliki tingkat loyalitas pelanggan yang lebih stabil.",
        ),
        "No": (
            "Tanpa layanan internet, pelanggan hanya mengandalkan telepon dasar dengan daya ikat ekosistem yang terbatas.",
            "Pelanggan tanpa layanan internet (hanya telepon dasar) secara historis memiliki tingkat perpindahan yang lebih rendah.",
        ),
    },
    "PaymentMethod": {
        "Electronic check": (
            "Pembayaran via Electronic check bersifat manual setiap bulan dan memiliki korelasi risiko perpindahan tertinggi.",
            "Meski membayar via Electronic check, kombinasi faktor lain pada profil ini tetap menahan risiko perpindahan.",
        ),
        "Mailed check": (
            "Pembayaran via Mailed check bersifat manual dengan gesekan transaksi yang berpotensi meningkatkan risiko pada profil ini.",
            "Pembayaran via Mailed check menunjukkan preferensi tradisional yang mendukung kestabilan pelanggan ini.",
        ),
        "Bank transfer (automatic)": (
            "Meski menggunakan autodebet transfer bank, profil pelanggan ini tetap menunjukkan sinyal risiko dari evaluasi tagihan.",
            "Pembayaran otomatis via transfer bank menciptakan kebiasaan pasif yang efektif menekan risiko perpindahan.",
        ),
        "Credit card (automatic)": (
            "Meski menggunakan autodebet kartu kredit, faktor profil lain tetap menimbulkan sinyal risiko pada pelanggan ini.",
            "Pembayaran otomatis via kartu kredit memudahkan transaksi dan memperkuat stabilitas retensi.",
        ),
    },
    "PaperlessBilling": {
        "Yes": (
            "Tagihan digital (paperless) meningkatkan perhatian aktif pelanggan terhadap rincian dan fluktuasi biaya bulanan.",
            "Tagihan digital (paperless) memberikan kemudahan akses yang selaras dengan kepuasan pelanggan ini.",
        ),
        "No": (
            "Meski menerima tagihan fisik (kertas), profil pelanggan ini tetap menunjukkan sinyal risiko relatif.",
            "Tagihan fisik (kertas) cenderung berkaitan dengan pola pembayaran rutin yang lebih stabil.",
        ),
    },
    "PhoneService": {
        "Yes": (
            "Meski memiliki layanan telepon aktif, profil pelanggan ini tetap menunjukkan kontribusi risiko relatif pada segmen ini.",
            "Layanan telepon aktif menambah dimensi konektivitas yang memperkuat keterikatan pelanggan.",
        ),
        "No": (
            "Tanpa layanan telepon, pelanggan hanya bergantung pada internet sehingga keterikatan lintas layanan lebih sempit.",
            "Meski tanpa layanan telepon, fokus pada layanan internet semata tidak meningkatkan risiko pada profil ini.",
        ),
    },
    "MultipleLines": {
        "Yes": (
            "Meski menggunakan beberapa saluran telepon, biaya tambahan atau interaksi paket tetap berkontribusi pada risiko relatif.",
            "Penggunaan beberapa saluran telepon menunjukkan ketergantungan lebih tinggi yang memperkuat retensi.",
        ),
        "No": (
            "Penggunaan satu saluran telepon menandakan utilisasi layanan yang minimal dengan switching barrier lebih rendah.",
            "Penggunaan satu saluran telepon sesuai dengan kebutuhan dasar pelanggan dan menjaga kestabilan biaya.",
        ),
        "No phone service": (
            "Pelanggan tidak memiliki layanan telepon sama sekali sehingga keterikatan lintas produk lebih terbatas.",
            "Ketiadaan layanan telepon tidak menjadi pemicu risiko dan tetap mendukung stabilitas pada segmen ini.",
        ),
    },
    "Partner": {
        "Yes": (
            "Meski memiliki pasangan, kombinasi faktor profil ini tetap menunjukkan sinyal risiko relatif pada keputusan langganan.",
            "Memiliki pasangan cenderung meningkatkan stabilitas kebutuhan rumah tangga dan memperkuat retensi.",
        ),
        "No": (
            "Pelanggan tanpa pasangan memiliki fleksibilitas lebih tinggi dalam mengevaluasi dan mengganti provider.",
            "Meski tanpa pasangan, status ini tidak menjadi pendorong risiko pada profil pelanggan ini.",
        ),
    },
    "Dependents": {
        "Yes": (
            "Meski memiliki tanggungan keluarga, faktor biaya atau kebutuhan layanan tetap memunculkan risiko relatif.",
            "Memiliki tanggungan keluarga menciptakan kebutuhan konektivitas stabil yang efektif menekan risiko perpindahan.",
        ),
        "No": (
            "Tanpa tanggungan keluarga, pelanggan lebih leluasa mengambil keputusan untuk berpindah provider.",
            "Meski tanpa tanggungan keluarga, profil pelanggan ini tetap menunjukkan kestabilan retensi.",
        ),
    },
    "gender": {
        "Male": (
            "Secara statistik, segmen pelanggan laki-laki pada interaksi profil ini sedikit meningkatkan risiko perpindahan.",
            "Secara statistik, segmen pelanggan laki-laki pada interaksi profil ini mendukung kecenderungan bertahan.",
        ),
        "Female": (
            "Secara statistik, segmen pelanggan perempuan pada interaksi profil ini sedikit meningkatkan risiko perpindahan.",
            "Secara statistik, segmen pelanggan perempuan pada interaksi profil ini mendukung kecenderungan bertahan.",
        ),
    },
    "TenureGroup": {
        "New": (
            "Kohort langganan baru (New, 0–12 bulan) berada pada fase paling rentan sebelum loyalitas terbentuk.",
            "Meski berada di kohort New (0–12 bulan), interaksi fitur lain pada profil ini justru menahan risiko perpindahan.",
        ),
        "Growing": (
            "Kohort berkembang (Growing, 13–24 bulan) masih berada dalam fase evaluasi nilai terhadap kompetitor.",
            "Kohort berkembang (Growing, 13–24 bulan) mulai membentuk kebiasaan penggunaan yang memperkuat retensi.",
        ),
        "Mature": (
            "Meski berada di kohort matang (Mature, 25–48 bulan), profil ini menunjukkan risiko evaluasi ulang layanan.",
            "Kohort matang (Mature, 25–48 bulan) mencerminkan konsistensi penggunaan yang menstabilkan retensi.",
        ),
        "Loyal": (
            "Meski berada di kohort loyal (Loyal, >48 bulan), sinyal risiko tetap muncul dari kombinasi faktor profil lain.",
            "Kohort loyal (Loyal, >48 bulan) menjadi jangkar retensi jangka panjang yang sangat kuat.",
        ),
    },
}


class SHAPService:
    """
    Manages TreeExplainer caching and exact parent-feature local attribution analysis
    for the LightGBM classifier step inside the churn pipeline.

    Note: When `InferenceService` applies an optional external probability calibrator
    outside the pipeline, `baseline_churn_prob` reflects the calibrated probability,
    whereas TreeSHAP values always reflect the underlying LightGBM classifier's raw
    log-odds margin (prior to post-hoc probability calibration).
    """

    def __init__(self, inference_service: Optional[InferenceService] = None):
        self.inference_service = inference_service or get_inference_service()
        self.pipeline = self.inference_service.pipeline
        self.fe_step = self.pipeline.named_steps["fe"]
        self.preprocessor_step = self.pipeline.named_steps["preprocessor"]
        self.classifier_step = self.pipeline.named_steps["classifier"]

        # Cache TreeExplainer on the underlying LightGBM classifier step.
        self.explainer = shap.TreeExplainer(self.classifier_step)
        self.feature_names: list[str] = list(self.preprocessor_step.get_feature_names_out())

        # Dynamically map every transformed column index back to its parent feature name.
        self.parent_feature_map: list[str] = self._build_parent_feature_map()
        self.parent_features: list[str] = list(dict.fromkeys(self.parent_feature_map))

    def _build_parent_feature_map(self) -> list[str]:
        """
        Inspects `self.preprocessor_step.transformers_` to dynamically map each
        encoded/transformed column index in exact `get_feature_names_out()` order
        to its parent (raw or engineered) feature name.

        Handles `OneHotEncoder` with `drop=None`, `drop='first'`, `drop='if_binary'`,
        or custom drops (directly or nested inside a `Pipeline`), numeric/passthrough
        transformers, and arbitrary additional transformers without hardcoding counts.
        """
        parent_map: list[str] = []
        feature_names_in = (
            [str(c) for c in self.preprocessor_step.feature_names_in_]
            if hasattr(self.preprocessor_step, "feature_names_in_")
            else None
        )

        def _resolve_cols(cols_spec: Any) -> list[str]:
            if isinstance(cols_spec, slice):
                if feature_names_in is not None:
                    return list(feature_names_in[cols_spec])
                return [str(i) for i in range(*cols_spec.indices(len(self.feature_names)))]
            if isinstance(cols_spec, str):
                return [cols_spec]
            resolved: list[str] = []
            for col in cols_spec:
                if isinstance(col, (int, np.integer)) and feature_names_in is not None:
                    resolved.append(feature_names_in[int(col)])
                else:
                    resolved.append(str(col))
            return resolved

        def _find_ohe(transformer: Any) -> Optional[OneHotEncoder]:
            if isinstance(transformer, OneHotEncoder):
                return transformer
            if isinstance(transformer, Pipeline):
                for _, step in transformer.steps:
                    if isinstance(step, OneHotEncoder):
                        return step
            return None

        def _map_ohe_columns(enc: OneHotEncoder, cols: list[str]) -> list[str]:
            mapped: list[str] = []
            n_features_outs = getattr(enc, "_n_features_outs", None)
            drop_idx_arr = getattr(enc, "drop_idx_", None)
            infrequent_arr = getattr(enc, "infrequent_categories_", None)

            for i, (col, cats) in enumerate(zip(cols, enc.categories_)):
                if n_features_outs is not None and i < len(n_features_outs):
                    n_out = int(n_features_outs[i])
                else:
                    n_out = len(cats)
                    if infrequent_arr is not None and infrequent_arr[i] is not None:
                        n_out = len(cats) - len(infrequent_arr[i]) + 1
                    if drop_idx_arr is not None and drop_idx_arr[i] is not None:
                        n_out -= 1
                mapped.extend([col] * max(n_out, 0))
            return mapped

        def _match_prefix(out_names: list[str], cols: list[str]) -> list[str]:
            cols_by_len = sorted(cols, key=len, reverse=True)
            mapped: list[str] = []
            for out_name in out_names:
                clean_out = str(out_name).split("__")[-1]
                matched_col = next(
                    (c for c in cols_by_len if clean_out == c or clean_out.startswith(f"{c}_")),
                    None,
                )
                mapped.append(matched_col if matched_col is not None else clean_out)
            return mapped

        transformers = getattr(self.preprocessor_step, "transformers_", None)
        if transformers is not None:
            for name, trans, cols_spec in transformers:
                if trans == "drop" or name == "drop":
                    continue
                cols = _resolve_cols(cols_spec)
                if not cols:
                    continue

                if trans == "passthrough":
                    parent_map.extend(cols)
                    continue

                ohe = _find_ohe(trans)
                if (
                    ohe is not None
                    and hasattr(ohe, "categories_")
                    and len(ohe.categories_) == len(cols)
                ):
                    parent_map.extend(_map_ohe_columns(ohe, cols))
                    continue

                if hasattr(trans, "get_feature_names_out"):
                    try:
                        out_names = [str(n) for n in trans.get_feature_names_out(cols)]
                    except TypeError:
                        out_names = [str(n) for n in trans.get_feature_names_out()]
                    if len(out_names) == len(cols):
                        parent_map.extend(cols)
                    else:
                        parent_map.extend(_match_prefix(out_names, cols))
                else:
                    parent_map.extend(cols)

        # Fallback guard if an unexpected transformer changed column counts.
        if len(parent_map) != len(self.feature_names):
            if feature_names_in is not None:
                fallback_map = _match_prefix(self.feature_names, feature_names_in)
            else:
                fallback_map = [str(n).split("__")[-1] for n in self.feature_names]
            if len(fallback_map) != len(self.feature_names):
                raise ValueError(
                    f"Parent feature map length ({len(parent_map)}) does not match "
                    f"transformed feature names length ({len(self.feature_names)})."
                )
            return fallback_map

        return parent_map

    def _transform_customer_features(self, df_clean: pd.DataFrame) -> np.ndarray:
        """Runs the feature engineer and preprocessor transforms."""
        X_fe = self.fe_step.transform(df_clean)
        X_trans = self.preprocessor_step.transform(X_fe)
        return X_trans

    def _format_feature_value(self, parent_feature: str, raw_value: Any) -> str:
        """Formats the unscaled parent feature value into a concise human-readable string."""
        if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
            return "N/A"

        if parent_feature == "tenure":
            months = _safe_int(raw_value)
            return f"{months} bulan" if months is not None else str(raw_value)
        if parent_feature in ("MonthlyCharges", "AverageMonthlyCost"):
            val = _safe_float(raw_value)
            return f"${val:.2f}/bln" if val is not None else str(raw_value)
        if parent_feature == "TotalCharges":
            val = _safe_float(raw_value)
            return f"${val:,.2f}" if val is not None else str(raw_value)
        if parent_feature == "MonthlyChargesRatio":
            val = _safe_float(raw_value)
            return f"{val:.2f}" if val is not None else str(raw_value)
        if parent_feature == "TotalServices":
            cnt = _safe_int(raw_value)
            return f"{cnt} layanan" if cnt is not None else str(raw_value)
        if parent_feature == "SeniorCitizen":
            flag = _safe_int(raw_value)
            if flag == 1:
                return "Yes (≥65 tahun)"
            if flag == 0:
                return "No (<65 tahun)"
            return str(raw_value)

        return str(raw_value)

    def _generate_business_explanation(
        self,
        parent_feature: str,
        raw_value: Any,
        shap_val: float,
        profile: Optional[CustomerProfile] = None,
    ) -> str:
        """
        Generates an accurate Indonesian business explanation conditioned on BOTH
        the customer's actual unscaled parent feature value and the SHAP direction
        (`is_risk = shap_val > 0`).
        """
        is_risk = shap_val > 0
        raw_str = "" if raw_value is None else str(raw_value).strip()

        # 1. Exact categorical lookup (covers 16 categorical/engineered-categorical features)
        cat_table = _CATEGORICAL_EXPLANATIONS.get(parent_feature)
        if cat_table is not None:
            pair = cat_table.get(raw_str)
            if pair is not None:
                return pair[0] if is_risk else pair[1]
            # Fallback if an unseen category value appears
            direction = "meningkatkan risiko perpindahan" if is_risk else "memperkuat retensi pelanggan"
            return f"Nilai '{raw_str}' pada fitur {parent_feature} secara statistik {direction}."

        # 2. SeniorCitizen (numeric binary 0/1)
        if parent_feature == "SeniorCitizen":
            flag = _safe_int(raw_value)
            if flag is None and profile is not None:
                flag = profile.SeniorCitizen
            if flag == 1:
                if is_risk:
                    return "Pelanggan warga senior (≥65 tahun) pada profil ini lebih sensitif terhadap biaya dan layanan sehingga meningkatkan risiko."
                return "Pelanggan warga senior (≥65 tahun) pada profil ini menunjukkan loyalitas yang memperkuat retensi."
            if flag == 0:
                if is_risk:
                    return "Status bukan warga senior (<65 tahun) pada kombinasi profil ini memiliki fleksibilitas berpindah yang lebih tinggi."
                return "Status bukan warga senior (<65 tahun) pada profil ini secara statistik mendukung stabilitas retensi."
            direction = "meningkatkan risiko perpindahan" if is_risk else "memperkuat retensi pelanggan"
            return f"Status warga senior ({raw_str}) secara statistik {direction}."

        # 3. tenure (months)
        if parent_feature == "tenure":
            months = _safe_int(raw_value)
            if months is None and profile is not None:
                months = profile.tenure
            if months is not None:
                if months <= 12:
                    if is_risk:
                        return f"Masa langganan baru ({months} bulan) menandakan loyalitas merek belum terbentuk kuat sehingga rentan berpindah."
                    return f"Meski masa langganan masih awal ({months} bulan), interaksi faktor lain membuat profil ini tetap stabil bertahan."
                if months <= 24:
                    if is_risk:
                        return f"Masa langganan menengah-awal ({months} bulan) masih berada dalam fase evaluasi nilai layanan."
                    return f"Masa langganan {months} bulan mulai membangun kebiasaan penggunaan yang membantu menahan risiko perpindahan."
                if months <= 48:
                    if is_risk:
                        return f"Meski masa langganan sudah {months} bulan, pola profil ini menunjukkan risiko kejenuhan atau evaluasi ulang layanan."
                    return f"Masa langganan matang ({months} bulan) memperkuat kestabilan dan loyalitas pelanggan."
                if is_risk:
                    return f"Meski telah berlangganan lama ({months} bulan), kombinasi faktor profil ini memunculkan sinyal risiko yang perlu diperhatikan."
                return f"Masa langganan panjang ({months} bulan) menjadi pilar loyalitas utama yang sangat kuat menahan risiko perpindahan."

        # 4. MonthlyCharges (USD/month)
        if parent_feature == "MonthlyCharges":
            mc = _safe_float(raw_value)
            if mc is None and profile is not None:
                mc = float(profile.MonthlyCharges)
            if mc is not None:
                if mc >= 70.0:
                    if is_risk:
                        return f"Tagihan bulanan tinggi (${mc:.2f}/bln) meningkatkan sensitivitas biaya dan mendorong risiko berpindah."
                    return f"Meski tagihan bulanan cukup tinggi (${mc:.2f}/bln), nilai layanan yang diterima dinilai sepadan sehingga mendukung retensi."
                if mc >= 40.0:
                    if is_risk:
                        return f"Tagihan bulanan menengah (${mc:.2f}/bln) ikut berkontribusi pada tekanan biaya relatif terhadap profil layanan."
                    return f"Tagihan bulanan (${mc:.2f}/bln) berada pada rentang wajar yang mendukung keberlanjutan langganan."
                if is_risk:
                    return f"Meski tagihan bulanan rendah (${mc:.2f}/bln), paket minimal ini memiliki hambatan berpindah yang rendah."
                return f"Tagihan bulanan terjangkau (${mc:.2f}/bln) menjaga kepuasan biaya dan memperkuat retensi pelanggan."

        # 5. TotalCharges (USD cumulative)
        if parent_feature == "TotalCharges":
            tc = _safe_float(raw_value)
            if tc is None and profile is not None:
                tc = float(profile.TotalCharges)
            if tc is not None:
                if tc < 500.0:
                    if is_risk:
                        return f"Total pengeluaran kumulatif rendah (${tc:,.2f}) mencerminkan masa hubungan singkat dengan switching barrier minimal."
                    return f"Meski total pengeluaran kumulatif masih rendah (${tc:,.2f}), interaksi fitur lain menahan risiko pada profil ini."
                if tc < 2000.0:
                    if is_risk:
                        return f"Total pengeluaran kumulatif menengah (${tc:,.2f}) pada profil ini masih disertai risiko evaluasi layanan."
                    return f"Total pengeluaran kumulatif (${tc:,.2f}) mencerminkan investasi layanan yang cukup baik dan mendukung retensi."
                if is_risk:
                    return f"Meski total pengeluaran kumulatif tinggi (${tc:,.2f}), kombinasi faktor lain memunculkan risiko kepergian pelanggan bernilai tinggi."
                return f"Total pengeluaran kumulatif tinggi (${tc:,.2f}) mencerminkan hubungan pelanggan jangka panjang yang kokoh."

        # 6. AverageMonthlyCost (engineered USD/month)
        if parent_feature == "AverageMonthlyCost":
            amc = _safe_float(raw_value)
            if amc is not None:
                if amc >= 70.0:
                    if is_risk:
                        return f"Rata-rata biaya bulanan historis tinggi (${amc:.2f}/bln) menambah sensitivitas harga sepanjang siklus langganan."
                    return f"Meski rata-rata biaya bulanan historis tinggi (${amc:.2f}/bln), pelanggan menunjukkan kenyamanan terhadap nilai layanan."
                if amc >= 40.0:
                    if is_risk:
                        return f"Rata-rata biaya bulanan historis (${amc:.2f}/bln) ikut berkontribusi pada potensi risiko pada segmen ini."
                    return f"Rata-rata biaya bulanan historis (${amc:.2f}/bln) tergolong stabil dan mendukung retensi pelanggan."
                if is_risk:
                    return f"Meski rata-rata biaya bulanan historis rendah (${amc:.2f}/bln), keterikatan layanan terbatas membuat risiko evaluasi tetap ada."
                return f"Rata-rata biaya bulanan historis yang rendah (${amc:.2f}/bln) membuat beban biaya terasa ringan bagi pelanggan."

        # 7. MonthlyChargesRatio (engineered current/average bill ratio)
        if parent_feature == "MonthlyChargesRatio":
            ratio = _safe_float(raw_value)
            if ratio is not None:
                if ratio > 1.05:
                    if is_risk:
                        return f"Rasio tagihan berjalan terhadap rata-rata historis tinggi ({ratio:.2f}x), mengindikasikan kenaikan biaya (bill-shock) yang meningkatkan risiko."
                    return f"Meski rasio tagihan berjalan di atas rata-rata historis ({ratio:.2f}x), kombinasi fitur pelanggan tetap menahan risiko berpindah."
                if ratio < 0.95:
                    if is_risk:
                        return f"Rasio tagihan berjalan lebih rendah dari rata-rata historis ({ratio:.2f}x), namun perubahan paket atau pola pakai tetap menyumbang risiko."
                    return f"Rasio tagihan berjalan lebih ringan dari rata-rata historis ({ratio:.2f}x), membantu meringankan persepsi biaya pelanggan."
                if is_risk:
                    return f"Meski rasio tagihan bulanan relatif stabil ({ratio:.2f}x), pada segmen pelanggan ini faktor tersebut tetap mendorong risiko."
                return f"Rasio tagihan bulanan yang stabil terhadap rata-rata historis ({ratio:.2f}x) menandakan tidak adanya kejutan tagihan dan mendukung retensi."

        # 8. TotalServices (engineered count of active services)
        if parent_feature == "TotalServices":
            cnt = _safe_int(raw_value)
            if cnt is not None:
                if cnt <= 2:
                    if is_risk:
                        return f"Jumlah layanan aktif sedikit ({cnt} layanan), sehingga hambatan berpindah (switching barrier) relatif rendah."
                    return f"Meski hanya mengaktifkan {cnt} layanan, kesederhanaan paket ini tetap selaras dengan stabilitas segmen pelanggan."
                if cnt <= 4:
                    if is_risk:
                        return f"Dengan {cnt} layanan aktif, tingkat bundling masih menengah dan belum sepenuhnya mengunci loyalitas pelanggan."
                    return f"Kombinasi {cnt} layanan aktif membentuk keterikatan penggunaan yang cukup baik dalam menahan perpindahan."
                if is_risk:
                    return f"Meski mengaktifkan banyak layanan ({cnt} layanan), beban paket keseluruhan atau ekspektasi performa tetap memunculkan risiko."
                return f"Banyaknya layanan terintegrasi ({cnt} layanan) menciptakan ekosistem penggunaan yang kuat dan memperbesar switching barrier."

        # Fallback for any future/unexpected feature
        direction = "meningkatkan risiko perpindahan" if is_risk else "memperkuat retensi pelanggan"
        clean_name = parent_feature.replace("_", " ")
        return f"Nilai '{self._format_feature_value(parent_feature, raw_value)}' pada faktor '{clean_name}' secara signifikan {direction}."

    def explain_customer(
        self,
        customer: Union[CustomerProfile, dict[str, Any]],
        top_k: int = 3,
    ) -> CustomerDiagnostic:
        """
        Computes TreeSHAP attributions aggregated exactly to parent features and
        returns top risk drivers and retention anchors.

        Note: If `InferenceService` applies an optional external calibrator,
        `baseline_churn_prob` reflects the calibrated probability from
        `predict_single`, while `shap_value` reflects the underlying LightGBM
        log-odds margin (exact by Shapley additivity across encoded columns).
        """
        if isinstance(customer, CustomerProfile):
            profile = customer
        elif hasattr(customer, "model_dump"):
            profile = CustomerProfile(**customer.model_dump())
        elif isinstance(customer, dict):
            profile = CustomerProfile(**customer)
        else:
            profile = CustomerProfile(**dict(customer))

        # Single baseline prediction (includes threshold & optional external calibration).
        inf_result = self.inference_service.predict_single(profile)

        # Preserve unscaled raw + engineered feature values in X_fe.
        df_clean = self.inference_service._prepare_dataframe(profile)
        X_fe = self.fe_step.transform(df_clean)
        X_trans = self.preprocessor_step.transform(X_fe)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()

        # Compute TreeSHAP values for class 1 (positive churn class).
        shap_res = self.explainer(X_trans)
        vals = np.asarray(shap_res.values)
        if vals.ndim == 3:
            churn_shap = vals[0, :, 1]
        elif vals.ndim == 2:
            if vals.shape[0] == 1 and vals.shape[1] == len(self.parent_feature_map):
                churn_shap = vals[0]
            elif vals.shape[1] == 2 and vals.shape[0] == len(self.parent_feature_map):
                churn_shap = vals[:, 1]
            else:
                churn_shap = vals[0]
        else:
            churn_shap = vals

        if len(churn_shap) != len(self.parent_feature_map):
            raise ValueError(
                f"SHAP output length ({len(churn_shap)}) does not match "
                f"parent feature map length ({len(self.parent_feature_map)})."
            )

        # Exact parent-feature SHAP aggregation (Shapley additivity over OHE columns).
        aggregated_shap: dict[str, float] = {parent: 0.0 for parent in self.parent_features}
        for idx, parent_name in enumerate(self.parent_feature_map):
            aggregated_shap[parent_name] += float(churn_shap[idx])

        row_fe = X_fe.iloc[0]
        feature_contributions: list[dict[str, Any]] = []
        for parent_name in self.parent_features:
            if parent_name in row_fe.index:
                raw_val = row_fe[parent_name]
            else:
                raw_val = getattr(profile, parent_name, None)

            s_val = aggregated_shap[parent_name]
            feature_contributions.append({
                "feature_name": parent_name,
                "raw_value": raw_val,
                "feature_value": self._format_feature_value(parent_name, raw_val),
                "shap_value": s_val,
                "rounded_shap": float(np.round(s_val, 4)),
            })

        # Sort for Risk Drivers (highest positive SHAP; exclude values that round to 0.0).
        sorted_risk = sorted(feature_contributions, key=lambda x: x["shap_value"], reverse=True)
        top_risks = [f for f in sorted_risk if f["rounded_shap"] > 0][:top_k]

        # Sort for Retention Anchors (lowest negative SHAP; exclude values that round to 0.0).
        sorted_anchors = sorted(feature_contributions, key=lambda x: x["shap_value"])
        top_anchors = [f for f in sorted_anchors if f["rounded_shap"] < 0][:top_k]

        risk_factors: list[SHAPFactor] = [
            SHAPFactor(
                feature_name=item["feature_name"],
                feature_value=item["feature_value"],
                shap_value=item["rounded_shap"],
                impact_type="RISK_DRIVER",
                human_explanation=self._generate_business_explanation(
                    item["feature_name"], item["raw_value"], item["shap_value"], profile=profile
                ),
            )
            for item in top_risks
        ]

        anchor_factors: list[SHAPFactor] = [
            SHAPFactor(
                feature_name=item["feature_name"],
                feature_value=item["feature_value"],
                shap_value=item["rounded_shap"],
                impact_type="RETENTION_ANCHOR",
                human_explanation=self._generate_business_explanation(
                    item["feature_name"], item["raw_value"], item["shap_value"], profile=profile
                ),
            )
            for item in top_anchors
        ]

        return CustomerDiagnostic(
            customer=profile.model_dump(),
            baseline_churn_prob=inf_result.churn_probability,
            decision_threshold=inf_result.optimal_threshold,
            is_at_risk=(inf_result.decision == "INTERVENE"),
            top_risk_drivers=risk_factors,
            top_retention_anchors=anchor_factors,
        )


_shap_service: Optional[SHAPService] = None


def get_shap_service() -> SHAPService:
    global _shap_service
    if _shap_service is None:
        _shap_service = SHAPService()
    return _shap_service
