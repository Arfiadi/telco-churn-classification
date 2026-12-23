"""
Unit tests for Governance Report integrity, joblib/report alignment,
threshold lookup deltas, and Population Stability Index (PSI) drift monitoring.
"""

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.services.governance_service import GovernanceService, get_governance_service
from src.services.inference_service import _reconstruct_economics_config

REPORT_PATH = Path("models/model_governance_report.json")
MODEL_PATH = Path("models/telco_churn_lgbm_pipeline.joblib")
PARQUET_PATH = Path("data/telco_churn.parquet")

REQUIRED_REPORT_KEYS = (
    "feature_ablation",
    "calibration_audit",
    "learning_curve",
    "threshold_curves",
    "policies",
    "roc_curve",
    "reliability_curve",
    "global_shap",
    "baseline_distributions",
)


def _assert_all_numbers_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value at {path}: {obj}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_numbers_finite(item, f"{path}[{idx}]")
        return
    pytest.fail(f"Unexpected non-JSON type at {path}: {type(obj)}")


@pytest.fixture
def gov_svc() -> GovernanceService:
    return get_governance_service(REPORT_PATH)


@pytest.fixture
def report_and_bundle():
    with REPORT_PATH.open("r", encoding="utf-8") as fh:
        report = json.load(fh)
    bundle = joblib.load(MODEL_PATH)
    return report, bundle


def test_governance_report_required_keys_and_finite_values(report_and_bundle):
    report, _ = report_and_bundle
    for key in REQUIRED_REPORT_KEYS:
        assert key in report, f"Missing required report key: {key}"
    _assert_all_numbers_finite(report)


def test_governance_report_matches_model_bundle(report_and_bundle):
    report, bundle = report_and_bundle
    bundle_meta = bundle["metadata"]
    report_meta = report["metadata"]

    assert bundle["optimal_threshold"] == report_meta["optimal_threshold"]
    assert bundle_meta["optimal_threshold"] == report_meta["optimal_threshold"]
    assert bundle_meta["test_auc"] == report_meta["test_auc"]
    assert report["metrics"]["test_auc"] == report_meta["test_auc"]

    bundle_econ = asdict(_reconstruct_economics_config(bundle.get("economics_config")))
    assert bundle_econ == report["economics_config"]


def test_policy_profitability_beats_default_050(report_and_bundle):
    report, _ = report_and_bundle
    policies = report["policies"]
    default_profit = policies["default_050"]["net_profit"]
    optimal_profit = policies["optimal_global"]["net_profit"]
    ev_profit = policies["customer_specific_ev"]["net_profit"]

    assert optimal_profit >= default_profit
    assert ev_profit >= default_profit


def test_get_metrics_at_threshold_deltas(gov_svc: GovernanceService):
    m_default = gov_svc.get_metrics_at_threshold(0.50, source="holdout")
    assert m_default["threshold"] == pytest.approx(0.50, abs=0.01)
    assert m_default["delta_profit_vs_default"] == pytest.approx(0.0, abs=1e-6)
    assert m_default["delta_recall_vs_default"] == pytest.approx(0.0, abs=1e-6)

    m_opt = gov_svc.get_metrics_at_threshold(0.18, source="holdout")
    assert m_opt["threshold"] == pytest.approx(0.18, abs=0.01)
    policies = gov_svc.report["policies"]
    expected_delta_profit = round(
        policies["optimal_global"]["net_profit"] - policies["default_050"]["net_profit"], 2
    )
    expected_delta_recall = round(
        policies["optimal_global"]["recall"] - policies["default_050"]["recall"], 4
    )
    assert m_opt["delta_profit_vs_default"] == pytest.approx(expected_delta_profit, abs=0.05)
    assert m_opt["delta_recall_vs_default"] == pytest.approx(expected_delta_recall, abs=0.001)


def test_compute_psi_drift_low_vs_high(gov_svc: GovernanceService):
    baseline_df = pd.read_parquet(PARQUET_PATH)
    low_drift = gov_svc.compute_psi_drift(baseline_df)
    assert low_drift["overall_status"] == "LOW_DRIFT"
    assert low_drift["max_psi"] < 0.10
    assert len(low_drift["features"]) > 0
    assert low_drift["tracked_rows"] == len(baseline_df)

    # Drastically shifted synthetic batch across all tracked numeric & categorical features
    shifted_df = pd.DataFrame(
        {
            "tenure": np.zeros(200, dtype=int),
            "MonthlyCharges": np.full(200, 500.0),
            "TotalCharges": np.zeros(200, dtype=float),
            "Contract": ["Two year"] * 200,
            "InternetService": ["No"] * 200,
            "PaymentMethod": ["Mailed check"] * 200,
        }
    )
    high_drift = gov_svc.compute_psi_drift(shifted_df)
    assert high_drift["overall_status"] == "HIGH_DRIFT"
    assert high_drift["max_psi"] >= 0.25
    assert all(f["status"] == "HIGH_DRIFT" for f in high_drift["features"])
