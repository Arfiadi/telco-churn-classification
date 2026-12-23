"""
Pydantic Contracts & Schema Specifications for Telco Churn Platform.
Enforces strict type safety and data integrity between UI, Service Layer, and LLM Agent.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class CustomerProfile(BaseModel):
    """
    Standard customer payload schema containing raw feature representations.
    """
    customer_id: Optional[str] = Field("CUST-UNKNOWN", description="Unique customer identifier")
    gender: str = Field(..., pattern=r"^(Male|Female)$")
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str = Field(..., pattern=r"^(Yes|No)$")
    Dependents: str = Field(..., pattern=r"^(Yes|No)$")
    tenure: int = Field(..., ge=0, le=100, description="Months with company")
    PhoneService: str = Field(..., pattern=r"^(Yes|No)$")
    MultipleLines: str = Field(..., pattern=r"^(Yes|No|No phone service)$")
    InternetService: str = Field(..., pattern=r"^(DSL|Fiber optic|No)$")
    OnlineSecurity: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    OnlineBackup: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    DeviceProtection: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    TechSupport: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    StreamingTV: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    StreamingMovies: str = Field(..., pattern=r"^(Yes|No|No internet service)$")
    Contract: str = Field(..., pattern=r"^(Month-to-month|One year|Two year)$")
    PaperlessBilling: str = Field(..., pattern=r"^(Yes|No)$")
    PaymentMethod: str = Field(
        ...,
        pattern=r"^(Electronic check|Mailed check|Bank transfer \(automatic\)|Credit card \(automatic\))$",
    )
    MonthlyCharges: float = Field(..., ge=10.0, le=200.0)
    TotalCharges: float = Field(..., ge=0.0, le=10000.0)

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def parse_total_charges(cls, v: Any) -> float:
        if isinstance(v, str):
            v_clean = v.strip()
            if v_clean == "":
                return 0.0
            return float(v_clean)
        return float(v)

    @model_validator(mode="after")
    def validate_service_dependencies(self) -> "CustomerProfile":
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError(
                "MultipleLines must be 'No phone service' when PhoneService is 'No'."
            )
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'."
            )

        internet_addons = (
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        )
        if self.InternetService == "No":
            invalid_addons = [
                name for name in internet_addons if getattr(self, name) != "No internet service"
            ]
            if invalid_addons:
                raise ValueError(
                    f"Fields {', '.join(invalid_addons)} must be 'No internet service' "
                    "when InternetService is 'No'."
                )
        else:
            invalid_addons = [
                name for name in internet_addons if getattr(self, name) == "No internet service"
            ]
            if invalid_addons:
                raise ValueError(
                    f"Fields {', '.join(invalid_addons)} cannot be 'No internet service' "
                    f"when InternetService is '{self.InternetService}'."
                )
        return self


class InferenceResult(BaseModel):
    """
    Evaluation output of the machine learning inference pipeline.
    """
    customer_id: str = "CUST-UNKNOWN"
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    optimal_threshold: float = Field(0.18, ge=0.0, le=1.0)
    decision: str = Field(..., pattern=r"^(INTERVENE|DO_NOT_INTERVENE)$")
    expected_loss: float = Field(..., ge=0.0)
    risk_level: str = Field(..., pattern=r"^(HIGH_RISK|MODERATE_RISK|LOW_RISK)$")
    margin_clv: float = Field(0.0, ge=0.0)
    customer_break_even_threshold: float = Field(0.18, ge=0.0, le=1.0)


class SHAPFactor(BaseModel):
    """
    Individual feature contribution extracted from TreeSHAP.
    """
    feature_name: str
    feature_value: str
    shap_value: float
    impact_type: str = Field(..., pattern=r"^(RISK_DRIVER|RETENTION_ANCHOR)$")
    human_explanation: str


class CustomerDiagnostic(BaseModel):
    """
    Composite explainability context containing raw profile, ML score, and SHAP contributors.
    """
    customer: CustomerProfile
    baseline_churn_prob: float
    decision_threshold: float = 0.18
    is_at_risk: bool
    top_risk_drivers: list[SHAPFactor]
    top_retention_anchors: list[SHAPFactor]

    @field_validator("customer", mode="before")
    @classmethod
    def coerce_customer(cls, v: Any) -> Any:
        if hasattr(v, "model_dump"):
            return v.model_dump()
        return v


class RetentionPerk(BaseModel):
    """
    Catalog item representing an approved corporate retention initiative.
    """
    perk_id: str
    name: str
    description: str
    cost_usd: float = Field(..., le=20.0, description="Cost must not exceed unit economic margin ($20)")
    feature_patch: dict[str, Any] = Field(..., description="Feature transformation simulated in ML model")
    target_drivers: list[str] = Field(..., description="SHAP features addressed by this perk")


class RetentionPlan(BaseModel):
    """
    Structured response contract generated by Agentic AI or Heuristic Fallback Engine.
    """
    root_cause_diagnosis: str = Field(
        ...,
        description="Ringkasan 2 kalimat tentang akar penyebab risiko churn berdasarkan nilai SHAP tertinggi."
    )
    recommended_package_name: str = Field(
        ...,
        description="Nama program retensi resmi yang ditawarkan kepada pelanggan."
    )
    incentive_cost_usd: float = Field(
        ...,
        ge=0.0,
        le=20.0,
        description="Total biaya program/diskon untuk perusahaan (wajib >= $0.00 dan <= $20.00)."
    )
    simulated_churn_prob: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilitas churn baru hasil komputasi pipeline ML setelah modifikasi fitur."
    )
    risk_reduction_pct: float = Field(
        ...,
        description="Persentase penurunan risiko churn: ((P_old - P_new) / P_old) * 100%."
    )
    projected_net_value_usd: float = Field(
        ...,
        description="Estimasi nilai keuntungan bersih yang diselamatkan perusahaan melalui intervensi ini."
    )
    outreach_script: str = Field(
        ...,
        description="Naskah percakapan empati dan persuasif untuk staf retensi via telepon atau WhatsApp."
    )
    confidence_level: str = Field(
        ...,
        pattern=r"^(HIGH|MEDIUM|LOW)$",
        description="Tingkat kepercayaan agen terhadap keberhasilan rencana berdasarkan data."
    )
    generation_source: str = Field(
        "OPENROUTER_AGENT",
        pattern=r"^(OPENROUTER_AGENT|GEMINI_AGENT|PYDANTIC_AI_AGENT|HEURISTIC_FALLBACK)$",
        description="Sumber eksekusi strategi: Live AI atau Fallback Rule Engine."
    )
    selected_perk_id: Optional[str] = Field(
        None,
        description="ID perk retensi yang dipilih dari katalog resmi."
    )
    is_observational_proxy: bool = Field(
        True,
        description="Menandakan estimasi nilai berbasis proxy observasional / counterfactual ML."
    )

    @field_validator("outreach_script")
    @classmethod
    def reject_forbidden_outreach_terms(cls, v: str) -> str:
        lowered = v.lower()
        forbidden_terms = ("churn", "berhenti berlangganan")
        matched = [term for term in forbidden_terms if term in lowered]
        if matched:
            terms = ", ".join(f"'{t}'" for t in matched)
            raise ValueError(
                f"Outreach script must not contain forbidden accusatory term(s): {terms}."
            )
        return v
