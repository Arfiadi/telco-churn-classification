"""
Deterministic Tools for Retention Agent & Heuristic Engine.
Provides what-if counterfactual churn simulation, unit economics ROI calculations,
and pre-approved retention package catalog queries.
"""

from typing import Any, Optional
import numpy as np

from src.services.economics import (
    DEFAULT_ECONOMICS,
    UnitEconomicsConfig,
    evaluate_intervention_roi,
)
from src.services.inference_service import get_inference_service
from src.services.schemas import CustomerProfile, RetentionPerk

# Perks that require an active internet subscription
_INTERNET_DEPENDENT_PERKS = frozenset({"PERK-TECH-SEC-BUNDLE", "PERK-DEVICE-PROTECT"})

# Pre-approved Corporate Retention Catalog ($C <= $20.00)
# target_drivers use aggregated parent feature names matching SHAPService output.
RETENTION_CATALOG: list[RetentionPerk] = [
    RetentionPerk(
        perk_id="PERK-CONTRACT-MIGRATE",
        name="Contract Migration Shield",
        description="Diskon tagihan $10/bulan selama 2 bulan (Total: $20) untuk komitmen kontrak 1 tahun.",
        cost_usd=20.00,
        feature_patch={"Contract": "One year"},
        target_drivers=["Contract", "tenure", "TenureGroup"],
    ),
    RetentionPerk(
        perk_id="PERK-TECH-SEC-BUNDLE",
        name="Tech Support & Security Bundle",
        description="Gratis fasilitas Tech Support dan Online Security selama 3 bulan (Biaya: $15).",
        cost_usd=15.00,
        feature_patch={"TechSupport": "Yes", "OnlineSecurity": "Yes"},
        target_drivers=["TechSupport", "OnlineSecurity", "InternetService"],
    ),
    RetentionPerk(
        perk_id="PERK-AUTOPAY-CASHBACK",
        name="Auto-Pay Loyalty Cashback",
        description="Cashback kredit tagihan $10 untuk migrasi dari tagihan manual ke Bank Transfer otomatis.",
        cost_usd=10.00,
        feature_patch={"PaymentMethod": "Bank transfer (automatic)"},
        target_drivers=["PaymentMethod"],
    ),
    RetentionPerk(
        perk_id="PERK-DEVICE-PROTECT",
        name="Device Protection Shield",
        description="Perlindungan ganti rugi perangkat keras gratis selama 2 bulan (Biaya: $10).",
        cost_usd=10.00,
        feature_patch={"DeviceProtection": "Yes"},
        target_drivers=["DeviceProtection", "TotalServices"],
    ),
    RetentionPerk(
        perk_id="PERK-LOYALTY-VIP",
        name="VIP Loyalty Appreciation",
        description="Apresiasi pelanggan setia: Kupon streaming gratis dan prioritas antrean CS (Biaya: $0).",
        cost_usd=0.00,
        feature_patch={},
        target_drivers=["Contract", "tenure", "TenureGroup"],
    ),
]


def get_eligible_retention_offers(
    customer_profile: CustomerProfile,
    max_budget_usd: float = 20.00,
) -> list[RetentionPerk]:
    """
    Returns pre-approved retention offers within the budget guardrail that are
    service-compatible and relevant to the customer's active profile.
    """
    eligible: list[RetentionPerk] = []
    cust_dict = customer_profile.model_dump()

    for perk in RETENTION_CATALOG:
        if perk.cost_usd > max_budget_usd:
            continue

        # Always retain the zero-cost loyalty option as a safe fallback within budget
        if perk.perk_id == "PERK-LOYALTY-VIP":
            eligible.append(perk)
            continue

        # Prevent contract downgrade for customers already on 1-year or 2-year contracts
        if perk.perk_id == "PERK-CONTRACT-MIGRATE" and customer_profile.Contract != "Month-to-month":
            continue

        # Skip internet add-on bundles when customer has no internet service
        if perk.perk_id in _INTERNET_DEPENDENT_PERKS and customer_profile.InternetService == "No":
            continue

        # For remaining perks with non-empty feature patches, include only if
        # at least one feature changes from the customer's current value
        if perk.feature_patch:
            if any(cust_dict.get(k) != v for k, v in perk.feature_patch.items()):
                eligible.append(perk)
        else:
            eligible.append(perk)

    return eligible


def simulate_churn_impact(
    customer_profile: CustomerProfile,
    feature_modifications: dict[str, Any],
) -> dict[str, float]:
    """
    Simulates an observational counterfactual what-if scenario by applying feature
    modifications to the customer profile and scoring through the ML pipeline.

    Returns:
        baseline_churn_prob: Original churn probability.
        simulated_churn_prob: Simulated churn probability after feature patch.
        absolute_drop: Absolute probability reduction (baseline - simulated).
        relative_drop_pct: Relative percentage drop ((P_old - P_new) / P_old) * 100%.
    """
    inference_svc = get_inference_service()

    # Score baseline
    base_res = inference_svc.predict_single(customer_profile)
    p_baseline = float(base_res.churn_probability)

    # Guard feature modifications: apply only keys present on CustomerProfile
    modified_data = customer_profile.model_dump()
    for key, value in (feature_modifications or {}).items():
        if key in modified_data:
            modified_data[key] = value

    # Re-validate cross-field service dependencies through CustomerProfile
    modified_profile = CustomerProfile(**modified_data)
    new_res = inference_svc.predict_single(modified_profile)
    p_new = float(new_res.churn_probability)

    abs_drop = float(np.round(p_baseline - p_new, 4))
    if p_baseline <= 0.0:
        rel_drop_pct = 0.0
    else:
        rel_drop_pct = float(np.round((abs_drop / p_baseline) * 100.0, 2))

    return {
        "baseline_churn_prob": p_baseline,
        "simulated_churn_prob": p_new,
        "absolute_drop": abs_drop,
        "relative_drop_pct": rel_drop_pct,
    }


def calculate_retention_roi(
    monthly_charges: float,
    current_prob: float,
    new_prob: float,
    incentive_cost: float,
    config: Optional[UnitEconomicsConfig] = None,
) -> dict[str, Any]:
    """
    Delegates retention unit-economic ROI evaluation to the unified economics engine.
    Defaults to DEFAULT_ECONOMICS for deterministic margin-adjusted calculations.
    Raises ValueError if incentive_cost is non-finite, negative, or exceeds budget guardrail.
    """
    active_config = config if config is not None else DEFAULT_ECONOMICS
    return evaluate_intervention_roi(
        monthly_charges=monthly_charges,
        current_prob=current_prob,
        new_prob=new_prob,
        incentive_cost=incentive_cost,
        config=active_config,
    )
