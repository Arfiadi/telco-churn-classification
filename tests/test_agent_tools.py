"""
Unit tests for deterministic Agent Tools (Simulation, Unified ROI, Perk Catalog Eligibility).
"""

import math
import pytest

from src.services.agent_tools import (
    calculate_retention_roi,
    get_eligible_retention_offers,
    simulate_churn_impact,
)
from src.services.schemas import CustomerProfile


@pytest.fixture
def profile():
    return CustomerProfile(
        customer_id="CUST-TOOL-TEST",
        gender="Male",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=5,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="No",
        StreamingTV="No",
        StreamingMovies="No",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=75.0,
        TotalCharges=375.0,
    )


def test_simulate_churn_impact_reduces_risk(profile: CustomerProfile):
    # Changing Month-to-month to One year should decrease churn probability
    sim = simulate_churn_impact(profile, {"Contract": "One year"})
    assert sim["baseline_churn_prob"] > sim["simulated_churn_prob"]
    assert sim["absolute_drop"] > 0
    assert sim["relative_drop_pct"] > 0


def test_calculate_retention_roi_unified_economics():
    # annual_clv = 80 * 12 = 960.0
    # margin_clv = 960.0 * 0.30 = 288.0
    # delta_prob = 0.70 - 0.35 = 0.35
    # saved_clv = round(0.35 * 0.50 * 288.0, 2) = 50.4
    # projected_net_value_usd = round(50.4 - 15.0, 2) = 35.4
    res = calculate_retention_roi(
        monthly_charges=80.0,
        current_prob=0.70,
        new_prob=0.35,
        incentive_cost=15.0,
    )
    assert res["annual_clv"] == 960.0
    assert res["margin_clv"] == 288.0
    assert res["delta_prob"] == pytest.approx(0.35)
    assert res["saved_clv"] == 50.4
    assert res["projected_net_value_usd"] == 35.4
    assert res["is_profitable"] is True
    assert res["is_observational_proxy"] is True


def test_calculate_retention_roi_zero_cost_no_inf_or_nan():
    res = calculate_retention_roi(
        monthly_charges=80.0,
        current_prob=0.70,
        new_prob=0.35,
        incentive_cost=0.0,
    )
    assert res["roi_pct"] == 0.0
    assert math.isfinite(res["roi_pct"])
    assert res["projected_net_value_usd"] == res["saved_clv"]
    assert res["is_observational_proxy"] is True


def test_calculate_retention_roi_budget_guardrail_exception():
    # Attempting incentive cost > $20.00 must raise ValueError
    with pytest.raises(ValueError, match="exceeds company budget guardrail"):
        calculate_retention_roi(
            monthly_charges=80.0,
            current_prob=0.70,
            new_prob=0.35,
            incentive_cost=25.0,
        )

    # Negative incentive cost must raise ValueError
    with pytest.raises(ValueError):
        calculate_retention_roi(
            monthly_charges=80.0,
            current_prob=0.70,
            new_prob=0.35,
            incentive_cost=-1.0,
        )


def test_get_eligible_retention_offers_default_budget(profile: CustomerProfile):
    offers = get_eligible_retention_offers(profile)
    assert len(offers) > 0
    for offer in offers:
        assert offer.cost_usd <= 20.00
    perk_ids = {offer.perk_id for offer in offers}
    assert "PERK-LOYALTY-VIP" in perk_ids


def test_get_eligible_retention_offers_no_internet_excludes_internet_addons():
    no_internet_profile = CustomerProfile(
        customer_id="CUST-NO-NET",
        gender="Male",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=10,
        PhoneService="Yes",
        MultipleLines="No",
        InternetService="No",
        OnlineSecurity="No internet service",
        OnlineBackup="No internet service",
        DeviceProtection="No internet service",
        TechSupport="No internet service",
        StreamingTV="No internet service",
        StreamingMovies="No internet service",
        Contract="Month-to-month",
        PaperlessBilling="No",
        PaymentMethod="Mailed check",
        MonthlyCharges=20.0,
        TotalCharges=200.0,
    )
    offers = get_eligible_retention_offers(no_internet_profile)
    perk_ids = {offer.perk_id for offer in offers}
    assert "PERK-TECH-SEC-BUNDLE" not in perk_ids
    assert "PERK-DEVICE-PROTECT" not in perk_ids
    assert "PERK-LOYALTY-VIP" in perk_ids


@pytest.mark.parametrize("contract_type", ["One year", "Two year"])
def test_get_eligible_retention_offers_contracted_excludes_migration(
    profile: CustomerProfile, contract_type: str
):
    contracted_profile = profile.model_copy(update={"Contract": contract_type})
    offers = get_eligible_retention_offers(contracted_profile)
    perk_ids = {offer.perk_id for offer in offers}
    assert "PERK-CONTRACT-MIGRATE" not in perk_ids
    assert "PERK-LOYALTY-VIP" in perk_ids


def test_get_eligible_retention_offers_vip_always_included_zero_budget(profile: CustomerProfile):
    offers = get_eligible_retention_offers(profile, max_budget_usd=0.0)
    perk_ids = {offer.perk_id for offer in offers}
    assert perk_ids == {"PERK-LOYALTY-VIP"}
    assert offers[0].cost_usd == 0.00
