"""
Unit tests for InferenceService (LightGBM Pipeline Runner, Batch Validation & Decision Logic).
"""

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.services.economics import (
    UnitEconomicsConfig,
    compute_customer_threshold,
    compute_expected_loss,
    compute_margin_clv,
)
from src.services.inference_service import (
    InferenceService,
    PlattCalibrator,
    get_inference_service,
    validate_batch_dataframe,
)
from src.services.schemas import CustomerProfile

GOVERNANCE_REPORT_PATH = Path("models/model_governance_report.json")


@pytest.fixture
def inference_svc():
    return get_inference_service()


@pytest.fixture
def governance_report():
    with GOVERNANCE_REPORT_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def high_risk_profile():
    return CustomerProfile(
        customer_id="CUST-TEST-HIGH",
        gender="Female",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=2,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="No",
        StreamingTV="Yes",
        StreamingMovies="No",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=89.5,
        TotalCharges=179.0,
    )


@pytest.fixture
def low_risk_profile():
    return CustomerProfile(
        customer_id="CUST-TEST-LOW",
        gender="Male",
        SeniorCitizen=0,
        Partner="Yes",
        Dependents="Yes",
        tenure=65,
        PhoneService="Yes",
        MultipleLines="Yes",
        InternetService="DSL",
        OnlineSecurity="Yes",
        OnlineBackup="Yes",
        DeviceProtection="Yes",
        TechSupport="Yes",
        StreamingTV="Yes",
        StreamingMovies="Yes",
        Contract="Two year",
        PaperlessBilling="No",
        PaymentMethod="Credit card (automatic)",
        MonthlyCharges=65.0,
        TotalCharges=4225.0,
    )


def test_model_loaded(inference_svc: InferenceService, governance_report: dict):
    assert inference_svc.pipeline is not None
    assert 0.05 <= inference_svc.optimal_threshold <= 0.90
    assert inference_svc.optimal_threshold == governance_report["metadata"]["optimal_threshold"]
    assert inference_svc.optimal_threshold == inference_svc.metadata["optimal_threshold"]
    assert isinstance(inference_svc.economics_config, UnitEconomicsConfig)
    assert asdict(inference_svc.economics_config) == governance_report["economics_config"]
    assert "fe" in inference_svc.pipeline.named_steps
    assert "preprocessor" in inference_svc.pipeline.named_steps
    assert "classifier" in inference_svc.pipeline.named_steps


def test_predict_single_high_risk(inference_svc: InferenceService, high_risk_profile: CustomerProfile):
    res = inference_svc.predict_single(high_risk_profile)
    raw_prob = float(inference_svc._predict_positive_probs(inference_svc._prepare_dataframe(high_risk_profile))[0])
    expected_margin_clv = compute_margin_clv(high_risk_profile.MonthlyCharges, inference_svc.economics_config)
    expected_break_even = compute_customer_threshold(
        high_risk_profile.MonthlyCharges, config=inference_svc.economics_config
    )

    assert res.customer_id == "CUST-TEST-HIGH"
    assert res.churn_probability >= inference_svc.optimal_threshold
    assert res.decision == "INTERVENE"
    assert res.risk_level in ["HIGH_RISK", "MODERATE_RISK"]
    assert res.margin_clv == expected_margin_clv
    assert res.expected_loss > 0
    assert res.expected_loss == compute_expected_loss(raw_prob, high_risk_profile.MonthlyCharges, inference_svc.economics_config)
    assert res.expected_loss == pytest.approx(round(res.churn_probability * res.margin_clv, 2), abs=0.05)
    assert res.customer_break_even_threshold == expected_break_even


def test_predict_single_low_risk(inference_svc: InferenceService, low_risk_profile: CustomerProfile):
    res = inference_svc.predict_single(low_risk_profile)
    raw_prob = float(inference_svc._predict_positive_probs(inference_svc._prepare_dataframe(low_risk_profile))[0])
    expected_margin_clv = compute_margin_clv(low_risk_profile.MonthlyCharges, inference_svc.economics_config)
    expected_break_even = compute_customer_threshold(
        low_risk_profile.MonthlyCharges, config=inference_svc.economics_config
    )

    assert res.customer_id == "CUST-TEST-LOW"
    assert res.churn_probability < inference_svc.optimal_threshold
    assert res.decision == "DO_NOT_INTERVENE"
    assert res.risk_level == "LOW_RISK"
    assert res.margin_clv == expected_margin_clv
    assert res.expected_loss == compute_expected_loss(raw_prob, low_risk_profile.MonthlyCharges, inference_svc.economics_config)
    assert res.expected_loss == pytest.approx(round(res.churn_probability * res.margin_clv, 2), abs=0.05)
    assert res.customer_break_even_threshold == expected_break_even


def test_empty_string_total_charges_handled(inference_svc: InferenceService):
    data = {
        "customer_id": "CUST-NEW-ZERO",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "No",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 20.0,
        "TotalCharges": "   ",  # Blank string edge case
    }
    profile = CustomerProfile(**data)
    res = inference_svc.predict_single(profile)
    assert 0.0 <= res.churn_probability <= 1.0


def test_predict_batch(
    inference_svc: InferenceService,
    high_risk_profile: CustomerProfile,
    low_risk_profile: CustomerProfile,
):
    df = pd.DataFrame([high_risk_profile.model_dump(), low_risk_profile.model_dump()])
    res_df = inference_svc.predict_batch(df)
    assert len(res_df) == 2
    for col in (
        "churn_probability",
        "decision",
        "margin_clv",
        "expected_loss",
        "customer_break_even_threshold",
    ):
        assert col in res_df.columns

    # Prioritized: higher expected loss first
    assert res_df.iloc[0]["expected_loss"] >= res_df.iloc[1]["expected_loss"]

    raw_probs = inference_svc._predict_positive_probs(inference_svc._prepare_dataframe(res_df))
    for i, (_, row) in enumerate(res_df.iterrows()):
        expected_margin = compute_margin_clv(float(row["MonthlyCharges"]), inference_svc.economics_config)
        expected_loss = compute_expected_loss(float(raw_probs[i]), float(row["MonthlyCharges"]), inference_svc.economics_config)
        expected_break_even = compute_customer_threshold(
            float(row["MonthlyCharges"]), config=inference_svc.economics_config
        )
        assert row["margin_clv"] == expected_margin
        assert row["expected_loss"] == expected_loss
        assert row["expected_loss"] == pytest.approx(round(float(row["churn_probability"]) * float(row["margin_clv"]), 2), abs=0.05)
        assert row["customer_break_even_threshold"] == expected_break_even


def test_validate_batch_dataframe_cases(high_risk_profile: CustomerProfile, low_risk_profile: CustomerProfile):
    # Valid DataFrame
    valid_df = pd.DataFrame([high_risk_profile.model_dump(), low_risk_profile.model_dump()])
    is_valid, errors = validate_batch_dataframe(valid_df)
    assert is_valid is True
    assert errors == []

    # Empty DataFrame
    empty_ok, empty_errors = validate_batch_dataframe(pd.DataFrame(columns=valid_df.columns))
    assert empty_ok is False
    assert any("empty" in err.lower() for err in empty_errors)

    # Missing required column
    missing_df = valid_df.drop(columns=["Contract"])
    missing_ok, missing_errors = validate_batch_dataframe(missing_df)
    assert missing_ok is False
    assert any("Contract" in err for err in missing_errors)

    # Blank/whitespace string and NaN TotalCharges tolerated
    blank_tc_df = valid_df.copy()
    blank_tc_df["TotalCharges"] = blank_tc_df["TotalCharges"].astype(object)
    blank_tc_df.loc[0, "TotalCharges"] = "   "
    blank_tc_df.loc[1, "TotalCharges"] = np.nan
    blank_ok, blank_errors = validate_batch_dataframe(blank_tc_df)
    assert blank_ok is True
    assert blank_errors == []

    # Non-numeric MonthlyCharges rejected
    bad_num_df = valid_df.copy()
    bad_num_df["MonthlyCharges"] = bad_num_df["MonthlyCharges"].astype(object)
    bad_num_df.loc[0, "MonthlyCharges"] = "not-a-number"
    bad_ok, bad_errors = validate_batch_dataframe(bad_num_df)
    assert bad_ok is False
    assert any("MonthlyCharges" in err for err in bad_errors)


def test_platt_calibrator_pickle_round_trip():
    probs = np.array([0.05, 0.12, 0.25, 0.40, 0.55, 0.72, 0.85, 0.93])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    cal = PlattCalibrator().fit(probs, y)
    restored = pickle.loads(pickle.dumps(cal))

    original_preds = cal.predict(probs)
    restored_preds = restored.predict(probs)
    assert np.allclose(original_preds, restored_preds)
    assert np.all((restored_preds >= 0.0) & (restored_preds <= 1.0))
