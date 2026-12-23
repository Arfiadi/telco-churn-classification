"""
Unit tests for unified unit economics (src/services/economics.py) and
strict Pydantic schema contracts (src/services/schemas.py).
"""

import math
import numpy as np
import pytest
from pydantic import ValidationError

from src.services.economics import (
    DEFAULT_ECONOMICS,
    UnitEconomicsConfig,
    compute_annual_revenue,
    compute_customer_specific_ev_profit,
    compute_customer_threshold,
    compute_expected_loss,
    compute_margin_clv,
    compute_portfolio_profit,
    evaluate_intervention_roi,
    get_economics_config,
)
from src.services.schemas import CustomerProfile, InferenceResult, RetentionPlan


def _valid_customer_payload(**overrides):
    base = {
        "customer_id": "CUST-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 1020.0,
    }
    base.update(overrides)
    return base


def _valid_retention_plan_payload(**overrides):
    base = {
        "root_cause_diagnosis": "Pelanggan berada pada kontrak bulanan dengan biaya tinggi tanpa layanan keamanan.",
        "recommended_package_name": "Loyalty Security Bundle",
        "incentive_cost_usd": 15.0,
        "simulated_churn_prob": 0.25,
        "risk_reduction_pct": 58.3,
        "projected_net_value_usd": 45.0,
        "outreach_script": "Halo, kami ingin menawarkan tambahan perlindungan layanan agar koneksi Anda lebih nyaman.",
        "confidence_level": "HIGH",
    }
    base.update(overrides)
    return base


class TestUnitEconomicsConfig:
    def test_defaults(self):
        cfg = UnitEconomicsConfig()
        assert cfg.horizon_months == 12
        assert cfg.gross_margin_rate == 0.30
        assert cfg.acceptance_rate == 0.50
        assert cfg.max_incentive_budget_usd == 20.00
        assert cfg.default_intervention_cost_usd == 20.00
        assert DEFAULT_ECONOMICS == cfg

    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("GROSS_MARGIN_RATE", "0.40")
        monkeypatch.setenv("ACCEPTANCE_RATE", "0.60")
        monkeypatch.setenv("MAX_INCENTIVE_BUDGET_USD", "25.50")
        monkeypatch.setenv("HORIZON_MONTHS", "24")

        cfg = get_economics_config()
        assert cfg.gross_margin_rate == 0.40
        assert cfg.acceptance_rate == 0.60
        assert cfg.max_incentive_budget_usd == 25.50
        assert cfg.horizon_months == 24
        assert cfg.default_intervention_cost_usd == 20.00


class TestCoreEconomicsFunctions:
    def test_annual_revenue_and_margin_clv(self):
        assert compute_annual_revenue(100.0) == 1200.0
        assert compute_margin_clv(100.0) == 360.0
        assert compute_annual_revenue(69.95) == 839.4
        assert compute_margin_clv(69.95) == 251.82

    def test_expected_loss(self):
        assert compute_expected_loss(0.5, 100.0) == 180.0
        assert compute_expected_loss(0.0, 100.0) == 0.0
        assert compute_expected_loss(0.75, 80.0) == 216.0

    def test_customer_threshold_normal_clamping_and_zero(self):
        # 20 / (0.5 * 360) = 20 / 180 = 0.1111
        assert compute_customer_threshold(100.0) == 0.1111
        # Custom intervention cost: 10 / (0.5 * 360) = 0.0556
        assert compute_customer_threshold(100.0, intervention_cost=10.0) == 0.0556
        # Very low charges -> clamped to 1.0 (20 / (0.5 * 18) = 2.2222)
        assert compute_customer_threshold(5.0) == 1.0
        # Negative cost -> clamped to 0.0
        assert compute_customer_threshold(100.0, intervention_cost=-5.0) == 0.0
        # Zero charges -> denom <= 0 -> 1.0
        assert compute_customer_threshold(0.0) == 1.0


class TestInterventionROI:
    def test_profitable_intervention(self):
        # margin_clv = 100 * 12 * 0.3 = 360
        # delta_prob = 0.6 - 0.3 = 0.3
        # saved_clv = 0.3 * 0.5 * 360 = 54.0
        # net_profit = 54.0 - 18.0 = 36.0
        # roi_pct = (36.0 / 18.0) * 100 = 200.0
        res = evaluate_intervention_roi(
            monthly_charges=100.0,
            current_prob=0.6,
            new_prob=0.3,
            incentive_cost=18.0,
        )
        assert res == {
            "annual_clv": 1200.0,
            "margin_clv": 360.0,
            "gross_margin_rate": 0.30,
            "acceptance_rate": 0.50,
            "delta_prob": pytest.approx(0.3),
            "saved_clv": 54.0,
            "incentive_cost": 18.0,
            "projected_net_value_usd": 36.0,
            "is_profitable": True,
            "roi_pct": 200.0,
            "is_observational_proxy": True,
        }

    def test_unprofitable_intervention_and_prob_increase_clamped(self):
        # new_prob > current_prob -> delta_prob clamped to 0.0
        res = evaluate_intervention_roi(
            monthly_charges=50.0,
            current_prob=0.2,
            new_prob=0.4,
            incentive_cost=10.0,
        )
        assert res["delta_prob"] == 0.0
        assert res["saved_clv"] == 0.0
        assert res["projected_net_value_usd"] == -10.0
        assert res["is_profitable"] is False
        assert res["roi_pct"] == -100.0
        assert res["is_observational_proxy"] is True

    def test_zero_cost_no_inf_or_nan(self):
        res = evaluate_intervention_roi(
            monthly_charges=80.0,
            current_prob=0.5,
            new_prob=0.2,
            incentive_cost=0.0,
        )
        assert res["roi_pct"] == 0.0
        assert math.isfinite(res["roi_pct"])
        assert res["is_profitable"] is True
        assert res["projected_net_value_usd"] == res["saved_clv"]

    def test_budget_guardrails(self):
        with pytest.raises(ValueError, match="exceeds company budget guardrail"):
            evaluate_intervention_roi(100.0, 0.7, 0.3, incentive_cost=20.01)

        with pytest.raises(ValueError):
            evaluate_intervention_roi(100.0, 0.7, 0.3, incentive_cost=-0.01)


class TestPortfolioProfit:
    def test_portfolio_profit_exact_math(self):
        # margin_clv: [360.0, 180.0, 288.0, 180.0]
        # threshold = 0.50 -> intervene on indices 0 (TP), 1 (FP)
        # TP saved = 0.5 * 360.0 = 180.0
        # total_cost = 2 * 20.0 = 40.0
        # net_profit = 140.0, roi_multiple = 180 / 40 = 4.5
        # TP=1, FP=1, FN=1, TN=1 -> recall=0.5, precision=0.5, f1=0.5
        res = compute_portfolio_profit(
            y_true=np.array([1, 0, 1, 0]),
            y_probs=np.array([0.8, 0.5, 0.3, 0.1]),
            monthly_charges=np.array([100.0, 50.0, 80.0, 50.0]),
            threshold=0.5,
        )
        assert res["threshold"] == 0.5
        assert res["tp"] == 1
        assert res["fp"] == 1
        assert res["fn"] == 1
        assert res["tn"] == 1
        assert res["intervened_count"] == 2
        assert res["total_saved_margin"] == 180.0
        assert res["total_cost"] == 40.0
        assert res["net_profit"] == 140.0
        assert res["roi_multiple"] == pytest.approx(4.5)
        assert res["recall"] == pytest.approx(0.5)
        assert res["precision"] == pytest.approx(0.5)
        assert res["f1"] == pytest.approx(0.5)

    def test_portfolio_profit_zero_interventions(self):
        res = compute_portfolio_profit(
            y_true=[1, 0],
            y_probs=[0.2, 0.1],
            monthly_charges=[100.0, 80.0],
            threshold=0.9,
        )
        assert res["intervened_count"] == 0
        assert res["total_cost"] == 0.0
        assert res["total_saved_margin"] == 0.0
        assert res["net_profit"] == 0.0
        assert res["roi_multiple"] == 0.0
        assert res["precision"] == 0.0
        assert res["recall"] == 0.0
        assert res["f1"] == 0.0

    def test_customer_specific_ev_profit_exact_math(self):
        # Customer 0: charge=100 -> margin_clv=360 -> threshold=0.1111; prob=0.15 -> intervene (TP)
        # Customer 1: charge=20  -> margin_clv=72  -> threshold=0.5556; prob=0.50 -> skip (FN)
        # Customer 2: charge=100 -> margin_clv=360 -> threshold=0.1111; prob=0.10 -> skip (TN)
        # Customer 3: charge=50  -> margin_clv=180 -> threshold=0.2222; prob=0.25 -> intervene (FP)
        charges = np.array([100.0, 20.0, 100.0, 50.0])
        res = compute_customer_specific_ev_profit(
            y_true=np.array([1, 1, 0, 0]),
            y_probs=np.array([0.15, 0.50, 0.10, 0.25]),
            monthly_charges=charges,
        )
        expected_mean_threshold = round(
            float(np.mean([0.1111, 0.5556, 0.1111, 0.2222])), 4
        )
        assert res["threshold"] is None
        assert res["mean_threshold"] == expected_mean_threshold
        assert res["tp"] == 1
        assert res["fp"] == 1
        assert res["fn"] == 1
        assert res["tn"] == 1
        assert res["intervened_count"] == 2
        assert res["total_saved_margin"] == 180.0
        assert res["total_cost"] == 40.0
        assert res["net_profit"] == 140.0
        assert res["roi_multiple"] == pytest.approx(4.5)

    def test_customer_specific_ev_profit_zero_interventions(self):
        res = compute_customer_specific_ev_profit(
            y_true=[1, 0],
            y_probs=[0.05, 0.01],
            monthly_charges=[50.0, 20.0],
        )
        assert res["threshold"] is None
        assert res["intervened_count"] == 0
        assert res["total_cost"] == 0.0
        assert res["net_profit"] == 0.0
        assert res["roi_multiple"] == 0.0

    def test_portfolio_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_portfolio_profit([1, 0], [0.5], [100.0, 50.0], 0.5)


class TestSchemaContracts:
    def test_customer_profile_valid_dependencies(self):
        # Phone=Yes, Internet=Fiber optic
        p1 = CustomerProfile(**_valid_customer_payload())
        assert p1.PhoneService == "Yes"

        # Phone=No, Internet=No
        p2 = CustomerProfile(
            **_valid_customer_payload(
                PhoneService="No",
                MultipleLines="No phone service",
                InternetService="No",
                OnlineSecurity="No internet service",
                OnlineBackup="No internet service",
                DeviceProtection="No internet service",
                TechSupport="No internet service",
                StreamingTV="No internet service",
                StreamingMovies="No internet service",
            )
        )
        assert p2.InternetService == "No"

    def test_customer_profile_invalid_phone_dependencies(self):
        with pytest.raises(ValidationError):
            CustomerProfile(
                **_valid_customer_payload(PhoneService="No", MultipleLines="Yes")
            )

        with pytest.raises(ValidationError):
            CustomerProfile(
                **_valid_customer_payload(
                    PhoneService="Yes", MultipleLines="No phone service"
                )
            )

    @pytest.mark.parametrize(
        "addon",
        [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ],
    )
    def test_customer_profile_invalid_internet_dependencies(self, addon):
        all_no_internet = {
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
        }
        all_no_internet[addon] = "Yes"
        with pytest.raises(ValidationError):
            CustomerProfile(**_valid_customer_payload(**all_no_internet))

        with pytest.raises(ValidationError):
            CustomerProfile(
                **_valid_customer_payload(
                    InternetService="DSL", **{addon: "No internet service"}
                )
            )

    def test_inference_result_new_defaults(self):
        res = InferenceResult(
            churn_probability=0.5,
            decision="INTERVENE",
            expected_loss=180.0,
            risk_level="MODERATE_RISK",
        )
        assert res.margin_clv == 0.0
        assert res.customer_break_even_threshold == 0.18

    def test_retention_plan_guardrails(self):
        plan = RetentionPlan(**_valid_retention_plan_payload())
        assert plan.selected_perk_id is None
        assert plan.is_observational_proxy is True

        with pytest.raises(ValidationError):
            RetentionPlan(**_valid_retention_plan_payload(incentive_cost_usd=-0.5))

        with pytest.raises(ValidationError):
            RetentionPlan(**_valid_retention_plan_payload(incentive_cost_usd=20.01))

        with pytest.raises(ValidationError):
            RetentionPlan(**_valid_retention_plan_payload(simulated_churn_prob=-0.01))

        with pytest.raises(ValidationError):
            RetentionPlan(**_valid_retention_plan_payload(simulated_churn_prob=1.01))

        with pytest.raises(ValidationError):
            RetentionPlan(
                **_valid_retention_plan_payload(
                    outreach_script="Kami melihat Anda berpotensi Churn bulan ini."
                )
            )

        with pytest.raises(ValidationError):
            RetentionPlan(
                **_valid_retention_plan_payload(
                    outreach_script="Mohon jangan Berhenti Berlangganan layanan kami."
                )
            )
