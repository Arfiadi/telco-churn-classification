"""
Unified Unit Economics Engine for Telco Churn Platform.
Provides a single source of truth for CLV, margin-adjusted expected loss,
customer-specific break-even thresholds, intervention ROI, and portfolio profit.
"""

from dataclasses import dataclass
import math
import os
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class UnitEconomicsConfig:
    """Immutable financial assumptions governing retention unit economics."""

    horizon_months: int = 12
    gross_margin_rate: float = 0.30
    acceptance_rate: float = 0.50
    max_incentive_budget_usd: float = 20.00
    default_intervention_cost_usd: float = 20.00


DEFAULT_ECONOMICS = UnitEconomicsConfig()


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def get_economics_config() -> UnitEconomicsConfig:
    """
    Build a UnitEconomicsConfig from environment overrides, falling back to defaults.
    Supported variables: GROSS_MARGIN_RATE, ACCEPTANCE_RATE,
    MAX_INCENTIVE_BUDGET_USD, HORIZON_MONTHS.
    """
    return UnitEconomicsConfig(
        horizon_months=_get_env_int("HORIZON_MONTHS", DEFAULT_ECONOMICS.horizon_months),
        gross_margin_rate=_get_env_float(
            "GROSS_MARGIN_RATE", DEFAULT_ECONOMICS.gross_margin_rate
        ),
        acceptance_rate=_get_env_float(
            "ACCEPTANCE_RATE", DEFAULT_ECONOMICS.acceptance_rate
        ),
        max_incentive_budget_usd=_get_env_float(
            "MAX_INCENTIVE_BUDGET_USD", DEFAULT_ECONOMICS.max_incentive_budget_usd
        ),
        default_intervention_cost_usd=DEFAULT_ECONOMICS.default_intervention_cost_usd,
    )


def compute_annual_revenue(
    monthly_charges: float,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> float:
    """Compute undiscounted revenue over the configured retention horizon."""
    return round(float(monthly_charges) * config.horizon_months, 2)


def compute_margin_clv(
    monthly_charges: float,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> float:
    """Compute gross-margin-adjusted CLV over the configured retention horizon."""
    return round(
        float(monthly_charges) * config.horizon_months * config.gross_margin_rate, 2
    )


def compute_expected_loss(
    churn_prob: float,
    monthly_charges: float,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> float:
    """Compute expected gross-margin loss at a given churn probability."""
    return round(float(churn_prob) * compute_margin_clv(monthly_charges, config), 2)


def compute_customer_threshold(
    monthly_charges: float,
    intervention_cost: Optional[float] = None,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> float:
    """
    Compute the customer-specific break-even churn probability threshold:
    cost / (acceptance_rate * margin_clv), clamped to [0.0, 1.0].
    """
    cost = (
        config.default_intervention_cost_usd
        if intervention_cost is None
        else float(intervention_cost)
    )
    margin_clv = compute_margin_clv(monthly_charges, config)
    denom = config.acceptance_rate * margin_clv
    if denom <= 0.0:
        return 1.0
    threshold = cost / denom
    return round(float(min(max(threshold, 0.0), 1.0)), 4)


def evaluate_intervention_roi(
    monthly_charges: float,
    current_prob: float,
    new_prob: float,
    incentive_cost: float,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> dict[str, Any]:
    """
    Evaluate unit-economic ROI for a proposed retention intervention.
    Enforces budget guardrails and flags results as observational proxies.
    """
    cost = float(incentive_cost)
    if not math.isfinite(cost):
        raise ValueError("Incentive cost must be a finite number.")
    if cost < 0.0:
        raise ValueError(f"Incentive cost (${cost:.2f}) cannot be negative.")
    if cost > config.max_incentive_budget_usd:
        raise ValueError(
            f"Incentive cost (${cost:.2f}) exceeds company budget guardrail "
            f"of ${config.max_incentive_budget_usd:.2f}."
        )

    annual_clv = compute_annual_revenue(monthly_charges, config)
    margin_clv = compute_margin_clv(monthly_charges, config)
    delta_prob = float(max(float(current_prob) - float(new_prob), 0.0))
    saved_clv = round(delta_prob * config.acceptance_rate * margin_clv, 2)
    net_profit = round(saved_clv - cost, 2)
    roi_pct = 0.0 if cost == 0.0 else round((net_profit / cost) * 100.0, 2)

    return {
        "annual_clv": float(annual_clv),
        "margin_clv": float(margin_clv),
        "gross_margin_rate": float(config.gross_margin_rate),
        "acceptance_rate": float(config.acceptance_rate),
        "delta_prob": float(delta_prob),
        "saved_clv": float(saved_clv),
        "incentive_cost": float(cost),
        "projected_net_value_usd": float(net_profit),
        "is_profitable": bool(net_profit > 0.0),
        "roi_pct": float(roi_pct),
        "is_observational_proxy": True,
    }


def _validate_portfolio_arrays(
    y_true: ArrayLike,
    y_probs: ArrayLike,
    monthly_charges: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=float)
    charges_arr = np.asarray(monthly_charges, dtype=float)
    if not (len(y_true_arr) == len(y_probs_arr) == len(charges_arr)):
        raise ValueError(
            "y_true, y_probs, and monthly_charges must all have the same length."
        )
    return y_true_arr, y_probs_arr, charges_arr


def _compute_portfolio_metrics(
    y_true_arr: np.ndarray,
    intervene: np.ndarray,
    charges_arr: np.ndarray,
    config: UnitEconomicsConfig,
) -> dict[str, Any]:
    margin_clv_arr = np.round(
        charges_arr * config.horizon_months * config.gross_margin_rate, 2
    )
    cost = float(config.default_intervention_cost_usd)

    tp_mask = intervene & (y_true_arr == 1)
    fp_mask = intervene & (y_true_arr == 0)
    fn_mask = (~intervene) & (y_true_arr == 1)
    tn_mask = (~intervene) & (y_true_arr == 0)

    tp = int(np.sum(tp_mask))
    fp = int(np.sum(fp_mask))
    fn = int(np.sum(fn_mask))
    tn = int(np.sum(tn_mask))
    intervened_count = tp + fp

    total_saved_margin = float(
        np.sum(config.acceptance_rate * margin_clv_arr[tp_mask])
    )
    total_cost = float(intervened_count * cost)
    net_profit = float(total_saved_margin - total_cost)
    roi_multiple = 0.0 if total_cost == 0.0 else float(total_saved_margin / total_cost)

    recall = 0.0 if (tp + fn) == 0 else float(tp / (tp + fn))
    precision = 0.0 if (tp + fp) == 0 else float(tp / (tp + fp))
    f1 = (
        0.0
        if (precision + recall) == 0.0
        else float(2.0 * precision * recall / (precision + recall))
    )

    return {
        "threshold": None,
        "net_profit": round(net_profit, 2),
        "total_cost": round(total_cost, 2),
        "total_saved_margin": round(total_saved_margin, 2),
        "roi_multiple": float(roi_multiple),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "intervened_count": intervened_count,
    }


def compute_portfolio_profit(
    y_true: ArrayLike,
    y_probs: ArrayLike,
    monthly_charges: ArrayLike,
    threshold: float,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> dict[str, Any]:
    """
    Compute vectorized portfolio profit and classification metrics when intervening
    on every customer with predicted churn probability >= threshold.
    """
    y_true_arr, y_probs_arr, charges_arr = _validate_portfolio_arrays(
        y_true, y_probs, monthly_charges
    )
    threshold_val = float(threshold)
    intervene = y_probs_arr >= threshold_val
    metrics = _compute_portfolio_metrics(y_true_arr, intervene, charges_arr, config)
    metrics["threshold"] = threshold_val
    return metrics


def compute_customer_specific_ev_profit(
    y_true: ArrayLike,
    y_probs: ArrayLike,
    monthly_charges: ArrayLike,
    config: UnitEconomicsConfig = DEFAULT_ECONOMICS,
) -> dict[str, Any]:
    """
    Compute portfolio profit when each customer uses their own break-even
    threshold from compute_customer_threshold(monthly_charges[i], config=config).
    """
    y_true_arr, y_probs_arr, charges_arr = _validate_portfolio_arrays(
        y_true, y_probs, monthly_charges
    )
    thresholds = np.array(
        [
            compute_customer_threshold(float(mc), config=config)
            for mc in charges_arr
        ],
        dtype=float,
    )
    intervene = y_probs_arr >= thresholds
    metrics = _compute_portfolio_metrics(y_true_arr, intervene, charges_arr, config)
    metrics["threshold"] = None
    metrics["mean_threshold"] = (
        round(float(np.mean(thresholds)), 4) if len(thresholds) > 0 else 0.0
    )
    return metrics
