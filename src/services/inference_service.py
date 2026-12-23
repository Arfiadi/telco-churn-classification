"""
Inference Service for Telco Churn Machine Learning Pipeline.
Handles model loading, optional post-hoc calibration, validation,
real-time/batch prediction, and unified unit-economic metrics.
"""

from dataclasses import fields
from pathlib import Path
from typing import Any, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.services.economics import (
    DEFAULT_ECONOMICS,
    UnitEconomicsConfig,
    compute_customer_threshold,
    compute_expected_loss,
    compute_margin_clv,
)
from src.services.schemas import CustomerProfile, InferenceResult
import src.transformers  # Ensure custom transformer is registered for unpickling


REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)

_NUMERIC_VALIDATION_COLUMNS: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)


class PlattCalibrator:
    """
    Picklable Platt scaling calibrator operating on clipped log-odds.
    Lives in inference_service so serving never imports training dependencies (e.g. optuna).
    """

    def __init__(self, eps: float = 1e-6, C: float = 1.0):
        self.eps = float(eps)
        self.C = float(C)
        self._lr: Optional[LogisticRegression] = None

    def _to_logit(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        X_logit = self._to_logit(probs)
        y_arr = np.asarray(y, dtype=int)
        self._lr = LogisticRegression(C=self.C, solver="lbfgs")
        self._lr.fit(X_logit, y_arr)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        if self._lr is None:
            raise RuntimeError("PlattCalibrator must be fitted before calling predict.")
        X_logit = self._to_logit(probs)
        calibrated = self._lr.predict_proba(X_logit)[:, 1]
        return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)


def validate_batch_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Validate an uploaded batch DataFrame before running inference.
    Checks non-emptiness, presence of all 19 required raw feature columns,
    and numeric parseability of tenure, MonthlyCharges, and TotalCharges
    (tolerating blank/whitespace strings and NaN in TotalCharges).
    """
    if not isinstance(df, pd.DataFrame):
        return False, ["Input must be a pandas DataFrame."]

    errors: list[str] = []
    if df.empty:
        errors.append("Dataset is empty (0 rows).")

    missing_cols = [c for c in REQUIRED_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing required feature column(s): {', '.join(missing_cols)}."
        )

    if not df.empty:
        for col in _NUMERIC_VALIDATION_COLUMNS:
            if col not in df.columns:
                continue
            series = df[col]
            if col == "TotalCharges":
                # Tolerate NaN and blank/whitespace strings (common for tenure == 0)
                non_null = series.dropna()
                if len(non_null) == 0:
                    continue
                is_blank = non_null.map(
                    lambda v: isinstance(v, str) and v.strip() == ""
                )
                to_check = non_null[~is_blank]
            else:
                to_check = series

            if len(to_check) == 0:
                continue

            parsed = pd.to_numeric(to_check, errors="coerce")
            invalid_mask = parsed.isna() | ~np.isfinite(parsed.to_numpy(dtype=float))
            n_invalid = int(invalid_mask.sum())
            if n_invalid > 0:
                samples = [
                    repr(v) for v in to_check.loc[invalid_mask].head(3).tolist()
                ]
                errors.append(
                    f"Column '{col}' contains {n_invalid} non-numeric or non-finite value(s) "
                    f"(examples: {', '.join(samples)})."
                )

    return len(errors) == 0, errors


def _reconstruct_economics_config(raw_cfg: Any) -> UnitEconomicsConfig:
    """Safely reconstruct UnitEconomicsConfig from serialized dict or fallback to defaults."""
    if isinstance(raw_cfg, UnitEconomicsConfig):
        return raw_cfg
    if not isinstance(raw_cfg, dict):
        return DEFAULT_ECONOMICS
    valid_names = {f.name for f in fields(UnitEconomicsConfig)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_names}
    try:
        return UnitEconomicsConfig(**filtered)
    except (TypeError, ValueError):
        return DEFAULT_ECONOMICS


class InferenceService:
    """
    Manages loading and executing the LightGBM Telco Churn Pipeline.
    Thread-safe and cached execution on CPU.
    """

    def __init__(self, model_path: Union[str, Path] = "models/telco_churn_lgbm_pipeline.joblib"):
        self.model_path = Path(model_path)
        self.pipeline = None
        self.calibrator = None
        self.optimal_threshold: float = 0.18
        self.economics_config: UnitEconomicsConfig = DEFAULT_ECONOMICS
        self.metadata: dict[str, Any] = {}
        self._load_model()

    def _load_model(self) -> None:
        """Loads serialized model bundle and extracts pipeline, calibrator, economics, and metadata."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {self.model_path.resolve()}")

        loaded = joblib.load(self.model_path)
        if isinstance(loaded, dict):
            self.pipeline = loaded["pipeline"]
            self.calibrator = loaded.get("calibrator", None)
            self.optimal_threshold = float(loaded.get("optimal_threshold", 0.18))
            self.economics_config = _reconstruct_economics_config(
                loaded.get("economics_config", None)
            )
            self.metadata = loaded.get("metadata", {})
        else:
            self.pipeline = loaded
            self.calibrator = None
            self.optimal_threshold = 0.18
            self.economics_config = DEFAULT_ECONOMICS
            self.metadata = {"model_name": "Standard Scikit-learn Pipeline"}

    def _prepare_dataframe(self, data: Any) -> pd.DataFrame:
        """
        Converts customer input into standard cleaned DataFrame for pipeline ingestion.
        Guaranteed to handle CustomerProfile instances, reloaded Pydantic models, dicts,
        DataFrames, Series, or any custom object.
        """
        if isinstance(data, pd.DataFrame):
            df = data.copy()
        elif isinstance(data, pd.Series):
            df = pd.DataFrame([data.to_dict()])
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
        elif hasattr(data, "model_dump"):
            try:
                dump = data.model_dump()
                df = pd.DataFrame([dump])
            except Exception:
                try:
                    df = pd.DataFrame([data.__dict__])
                except Exception:
                    df = pd.DataFrame([dict(data)])
        elif hasattr(data, "dict") and callable(getattr(data, "dict")):
            df = pd.DataFrame([data.dict()])
        elif type(data).__name__ == "CustomerProfile" or hasattr(data, "__dict__"):
            if hasattr(data, "model_fields"):
                d = {k: getattr(data, k) for k in data.model_fields.keys() if hasattr(data, k)}
                df = pd.DataFrame([d])
            else:
                clean_dict = {k: v for k, v in data.__dict__.items() if not k.startswith("_")}
                df = pd.DataFrame([clean_dict])
        else:
            try:
                df = pd.DataFrame([dict(data)])
            except Exception:
                raise ValueError(f"Unsupported data type for inference: {type(data)}")

        # Exclude non-feature identification and target columns if present
        cols_to_drop = [c for c in ["customer_id", "customerID", "Churn", "churn"] if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        # Sanitize TotalCharges (blank/whitespace strings -> NaN for TelcoFeatureEngineer & SimpleImputer)
        if "TotalCharges" in df.columns:
            cleaned_tc = df["TotalCharges"].replace(r"^\s*$", np.nan, regex=True)
            df["TotalCharges"] = pd.to_numeric(cleaned_tc, errors="coerce")

        # Ensure integer numeric columns are cast
        for col in ["tenure", "SeniorCitizen"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        if "MonthlyCharges" in df.columns:
            df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)

        return df

    def _predict_positive_probs(self, df_clean: pd.DataFrame) -> np.ndarray:
        """Compute class-1 churn probabilities, applying optional post-hoc calibrator."""
        raw_probs = np.asarray(self.pipeline.predict_proba(df_clean)[:, 1], dtype=float)
        if self.calibrator is not None:
            probs = np.asarray(self.calibrator.predict(raw_probs), dtype=float)
        else:
            probs = raw_probs
        return np.clip(probs, 0.0, 1.0)

    def predict_single(
        self,
        customer: Union[CustomerProfile, dict[str, Any]],
        custom_threshold: Optional[float] = None,
    ) -> InferenceResult:
        """
        Performs single customer churn inference with unified unit-economic evaluation.
        """
        if isinstance(customer, dict):
            customer_id = customer.get("customer_id") or customer.get("customerID") or "CUST-UNKNOWN"
            raw_mc = customer.get("MonthlyCharges")
        else:
            customer_id = getattr(customer, "customer_id", None) or getattr(customer, "customerID", None) or "CUST-UNKNOWN"
            raw_mc = getattr(customer, "MonthlyCharges", None)
        monthly_charges = float(raw_mc) if raw_mc is not None else 0.0

        df = self._prepare_dataframe(customer)
        churn_prob = float(self._predict_positive_probs(df)[0])

        active_threshold = (
            float(custom_threshold) if custom_threshold is not None else self.optimal_threshold
        )
        decision = "INTERVENE" if churn_prob >= active_threshold else "DO_NOT_INTERVENE"

        margin_clv = compute_margin_clv(monthly_charges, self.economics_config)
        expected_loss = compute_expected_loss(churn_prob, monthly_charges, self.economics_config)
        customer_break_even_threshold = compute_customer_threshold(
            monthly_charges, config=self.economics_config
        )

        # Risk level tiers
        if churn_prob >= 0.60:
            risk_level = "HIGH_RISK"
        elif churn_prob >= active_threshold:
            risk_level = "MODERATE_RISK"
        else:
            risk_level = "LOW_RISK"

        return InferenceResult(
            customer_id=str(customer_id),
            churn_probability=float(np.round(churn_prob, 4)),
            optimal_threshold=float(np.round(active_threshold, 4)),
            decision=decision,
            expected_loss=expected_loss,
            risk_level=risk_level,
            margin_clv=margin_clv,
            customer_break_even_threshold=customer_break_even_threshold,
        )

    def predict_batch(
        self,
        df: pd.DataFrame,
        custom_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Runs vectorized batch predictions with unified unit-economic columns
        and sorts customers by priority (Expected Loss descending).
        """
        active_threshold = (
            float(custom_threshold) if custom_threshold is not None else self.optimal_threshold
        )
        df_clean = self._prepare_dataframe(df)
        churn_probs = self._predict_positive_probs(df_clean)

        result_df = df.copy()
        result_df["churn_probability"] = np.round(churn_probs, 4)
        result_df["optimal_threshold"] = float(np.round(active_threshold, 4))
        result_df["decision"] = np.where(
            churn_probs >= active_threshold, "INTERVENE", "DO_NOT_INTERVENE"
        )

        m_charges = (
            pd.to_numeric(result_df["MonthlyCharges"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        result_df["margin_clv"] = [
            compute_margin_clv(mc, self.economics_config) for mc in m_charges
        ]
        result_df["expected_loss"] = [
            compute_expected_loss(p, mc, self.economics_config)
            for p, mc in zip(churn_probs, m_charges)
        ]
        result_df["customer_break_even_threshold"] = [
            compute_customer_threshold(mc, config=self.economics_config)
            for mc in m_charges
        ]

        # Risk tiering
        conditions = [
            churn_probs >= 0.60,
            churn_probs >= active_threshold,
        ]
        choices = ["HIGH_RISK", "MODERATE_RISK"]
        result_df["risk_level"] = np.select(conditions, choices, default="LOW_RISK")

        # Sort descending by expected loss to prioritize intervention queue
        result_df = result_df.sort_values(by="expected_loss", ascending=False).reset_index(drop=True)
        return result_df


# Module-level singleton instance for convenient access
_inference_service: Optional[InferenceService] = None


def get_inference_service(
    model_path: Union[str, Path] = "models/telco_churn_lgbm_pipeline.joblib",
) -> InferenceService:
    global _inference_service
    resolved = Path(model_path).resolve()
    if _inference_service is None or _inference_service.model_path.resolve() != resolved:
        _inference_service = InferenceService(model_path=model_path)
    return _inference_service
