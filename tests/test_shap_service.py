"""
Unit tests for SHAPService (TreeExplainer, Parent-Feature Aggregation, and Business Explanations).
"""

import pytest
from src.services.schemas import CustomerProfile
from src.services.shap_service import SHAPService, get_shap_service


@pytest.fixture
def shap_svc():
    return get_shap_service()


@pytest.fixture
def sample_customer():
    return CustomerProfile(
        customer_id="CUST-SHAP-TEST",
        gender="Female",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=3,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="No",
        StreamingTV="Yes",
        StreamingMovies="Yes",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=90.0,
        TotalCharges=270.0,
    )


def test_shap_service_initialization(shap_svc: SHAPService):
    assert shap_svc.explainer is not None
    assert len(shap_svc.parent_feature_map) == len(shap_svc.feature_names)
    for expected_parent in ("AverageMonthlyCost", "TenureGroup", "Contract", "TechSupport"):
        assert expected_parent in shap_svc.parent_features
    assert all("__" not in name for name in shap_svc.parent_features)


def test_explain_customer_returns_diagnostic(shap_svc: SHAPService, sample_customer: CustomerProfile):
    diagnostic = shap_svc.explain_customer(sample_customer, top_k=3)
    assert diagnostic.customer["customer_id"] if isinstance(diagnostic.customer, dict) else diagnostic.customer.customer_id == "CUST-SHAP-TEST"
    assert diagnostic.is_at_risk is True
    assert len(diagnostic.top_risk_drivers) <= 3
    assert len(diagnostic.top_retention_anchors) <= 3

    # No duplicate parent names or transformer prefixes across combined drivers/anchors
    combined = diagnostic.top_risk_drivers + diagnostic.top_retention_anchors
    names = [f.feature_name for f in combined]
    assert len(names) == len(set(names))
    assert all("__" not in name for name in names)

    # All risk drivers have positive SHAP
    for rd in diagnostic.top_risk_drivers:
        assert rd.shap_value > 0
        assert rd.impact_type == "RISK_DRIVER"
        assert len(rd.human_explanation) > 10

    # All anchors have negative SHAP
    for anchor in diagnostic.top_retention_anchors:
        assert anchor.shap_value < 0
        assert anchor.impact_type == "RETENTION_ANCHOR"
        assert len(anchor.human_explanation) > 10


def test_tech_support_and_online_security_yes_regression(shap_svc: SHAPService):
    """Customer with active TechSupport/OnlineSecurity='Yes' must never see absence wording."""
    active_addons_customer = CustomerProfile(
        customer_id="CUST-ACTIVE-ADDONS",
        gender="Female",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=4,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="Yes",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="Yes",
        StreamingTV="Yes",
        StreamingMovies="No",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=95.0,
        TotalCharges=380.0,
    )

    diagnostic = shap_svc.explain_customer(active_addons_customer, top_k=23)
    factors = {f.feature_name: f for f in diagnostic.top_risk_drivers + diagnostic.top_retention_anchors}

    for feature_name in ("TechSupport", "OnlineSecurity"):
        if feature_name in factors:
            explanation_lower = factors[feature_name].human_explanation.lower()
            assert "tidak berlangganan" not in explanation_lower
            assert "tanpa " not in explanation_lower

        # Explicitly verify BOTH SHAP directions directly
        for shap_val in (0.25, -0.25):
            msg = shap_svc._generate_business_explanation(
                feature_name, "Yes", shap_val, profile=active_addons_customer
            ).lower()
            assert "tidak berlangganan" not in msg, f"{feature_name}=Yes ({shap_val}) leaked 'tidak berlangganan'"
            assert "tanpa " not in msg, f"{feature_name}=Yes ({shap_val}) leaked 'tanpa '"


def test_engineered_features_unscaled_human_readable_values(shap_svc: SHAPService, sample_customer: CustomerProfile):
    diagnostic = shap_svc.explain_customer(sample_customer, top_k=23)
    factors = {f.feature_name: f for f in diagnostic.top_risk_drivers + diagnostic.top_retention_anchors}

    df_clean = shap_svc.inference_service._prepare_dataframe(sample_customer)
    row_fe = shap_svc.fe_step.transform(df_clean).iloc[0]

    amc_val = factors["AverageMonthlyCost"].feature_value if "AverageMonthlyCost" in factors else shap_svc._format_feature_value("AverageMonthlyCost", row_fe["AverageMonthlyCost"])
    ts_val = factors["TotalServices"].feature_value if "TotalServices" in factors else shap_svc._format_feature_value("TotalServices", row_fe["TotalServices"])
    tg_val = factors["TenureGroup"].feature_value if "TenureGroup" in factors else shap_svc._format_feature_value("TenureGroup", row_fe["TenureGroup"])

    assert "$" in amc_val
    assert "layanan" in ts_val.lower()
    assert tg_val in {"New", "Growing", "Mature", "Loyal"}
