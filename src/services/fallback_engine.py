"""
Offline Heuristic Retention Rule Engine.
Provides deterministic, exhaustive ROI-optimizing fallback when external LLM APIs
are unreachable, throttled, or disabled.
"""

from typing import Any, Optional

from src.services.agent_tools import (
    RETENTION_CATALOG,
    calculate_retention_roi,
    get_eligible_retention_offers,
    simulate_churn_impact,
)
from src.services.schemas import CustomerDiagnostic, CustomerProfile, RetentionPerk, RetentionPlan
from src.services.shap_service import get_shap_service


def _extract_parent_feature_name(feature_name: str) -> str:
    """Strips optional sklearn transformer/one-hot suffixes to obtain parent feature name."""
    cleaned = feature_name.split("__")[-1].strip()
    if "_" in cleaned:
        cleaned = cleaned.split("_", 1)[0].strip()
    return cleaned


class HeuristicRetentionEngine:
    """
    Deterministic ROI-optimizing fallback engine that evaluates all eligible
    retention offers via ML counterfactual simulation and margin-adjusted unit economics,
    tie-breaking by SHAP parent risk driver alignment.
    """

    def __init__(self):
        self.shap_service = get_shap_service()

    def _get_vip_fallback_perk(self, eligible_offers: list[RetentionPerk]) -> RetentionPerk:
        for perk in eligible_offers:
            if perk.perk_id == "PERK-LOYALTY-VIP":
                return perk
        for perk in RETENTION_CATALOG:
            if perk.perk_id == "PERK-LOYALTY-VIP":
                return perk
        raise RuntimeError("PERK-LOYALTY-VIP missing from RETENTION_CATALOG.")

    def generate_plan(
        self,
        customer: CustomerProfile,
        diagnostic: Optional[CustomerDiagnostic] = None,
    ) -> RetentionPlan:
        """
        Evaluates eligible offers exhaustively for expected net value and returns
        a validated RetentionPlan without spending budget on negative-EV interventions.
        """
        if diagnostic is None:
            diagnostic = self.shap_service.explain_customer(customer)

        eligible_offers = get_eligible_retention_offers(customer)
        vip_perk = self._get_vip_fallback_perk(eligible_offers)

        top_risk_drivers = diagnostic.top_risk_drivers[:3]
        top_risk_parents = {
            _extract_parent_feature_name(r.feature_name).lower()
            for r in top_risk_drivers
        }

        risk_labels = []
        for r in diagnostic.top_risk_drivers[:2]:
            parent_name = _extract_parent_feature_name(r.feature_name)
            val = r.feature_value
            if val:
                risk_labels.append(f"{parent_name} ({val})")
            else:
                risk_labels.append(parent_name)
        risk_summary_text = " dan ".join(risk_labels) if risk_labels else "profil langganan"

        # Non-at-risk customers immediately receive the zero-cost loyalty appreciation option
        if not diagnostic.is_at_risk:
            selected_perk = vip_perk
            sim_res = simulate_churn_impact(customer, {})
            roi_res = calculate_retention_roi(
                monthly_charges=customer.MonthlyCharges,
                current_prob=sim_res["baseline_churn_prob"],
                new_prob=sim_res["simulated_churn_prob"],
                incentive_cost=0.0,
            )
        else:
            best_choice: Optional[tuple[RetentionPerk, dict[str, float], dict[str, Any], int]] = None
            for perk in eligible_offers:
                sim_res_cand = simulate_churn_impact(customer, perk.feature_patch)
                roi_res_cand = calculate_retention_roi(
                    monthly_charges=customer.MonthlyCharges,
                    current_prob=sim_res_cand["baseline_churn_prob"],
                    new_prob=sim_res_cand["simulated_churn_prob"],
                    incentive_cost=perk.cost_usd,
                )
                net_value = float(roi_res_cand["projected_net_value_usd"])
                if net_value <= 0.0:
                    continue

                shap_match_count = sum(
                    1
                    for driver in perk.target_drivers
                    if _extract_parent_feature_name(driver).lower() in top_risk_parents
                )
                cand_score = (net_value, shap_match_count)
                if best_choice is None:
                    best_choice = (perk, sim_res_cand, roi_res_cand, shap_match_count)
                else:
                    best_score = (float(best_choice[2]["projected_net_value_usd"]), best_choice[3])
                    if cand_score > best_score:
                        best_choice = (perk, sim_res_cand, roi_res_cand, shap_match_count)

            if best_choice is not None:
                selected_perk, sim_res, roi_res, _ = best_choice
            else:
                # Never burn retention budget on negative-EV interventions
                selected_perk = vip_perk
                sim_res = simulate_churn_impact(customer, {})
                roi_res = calculate_retention_roi(
                    monthly_charges=customer.MonthlyCharges,
                    current_prob=sim_res["baseline_churn_prob"],
                    new_prob=sim_res["simulated_churn_prob"],
                    incentive_cost=0.0,
                )

        # Root cause 2-sentence synthesis referencing parent SHAP risk drivers cleanly
        if not diagnostic.is_at_risk:
            root_cause = (
                f"Pelanggan menunjukkan profil loyalitas stabil dengan probabilitas churn baseline rendah "
                f"({sim_res['baseline_churn_prob'] * 100:.1f}%). "
                f"Komitmen kontrak ({customer.Contract}) dan masa langganan ({customer.tenure} bulan) "
                f"menjadi penahan retensi yang kuat, sehingga intervensi difokuskan pada apresiasi loyalitas tanpa biaya."
            )
        elif selected_perk.perk_id == "PERK-LOYALTY-VIP":
            root_cause = (
                f"Pelanggan menunjukkan sensitivitas risiko pada faktor {risk_summary_text} dengan probabilitas "
                f"churn baseline sebesar {sim_res['baseline_churn_prob'] * 100:.1f}%. "
                f"Namun, simulasi unit economics menunjukkan belum ada insentif berbiaya yang menghasilkan nilai bersih positif, "
                f"sehingga dipilih program apresiasi loyalitas tanpa biaya ($0.00) untuk menjaga margin."
            )
        else:
            root_cause = (
                f"Pelanggan menunjukkan sensitivitas tinggi terhadap faktor {risk_summary_text} dengan probabilitas "
                f"churn baseline sebesar {sim_res['baseline_churn_prob'] * 100:.1f}%. "
                f"Berdasarkan simulasi kontrafaktual observasional, paket '{selected_perk.name}' memberikan proyeksi "
                f"nilai bersih tertinggi di antara seluruh opsi yang memenuhi syarat."
            )

        # Empathetic Bahasa Indonesia outreach copywriting (never mentions 'churn' or 'berhenti berlangganan')
        cust_id = customer.customer_id or "Pelanggan Setia"
        if not diagnostic.is_at_risk or selected_perk.perk_id == "PERK-LOYALTY-VIP":
            outreach_script = (
                f"Halo Bapak/Ibu {cust_id}, terima kasih banyak atas kesetiaan Anda menggunakan layanan kami selama "
                f"{customer.tenure} bulan dengan kontrak {customer.Contract}. Sebagai wujud apresiasi tulus kami, "
                f"kami menghadirkan program istimewa '{selected_perk.name}'. Melalui program ini, Anda dapat menikmati "
                f"{selected_perk.description} sebagai bentuk terima kasih kami. Apakah ada hal lain yang dapat kami bantu "
                f"untuk memaksimalkan kenyamanan layanan Anda hari ini?"
            )
        else:
            outreach_script = (
                f"Halo Bapak/Ibu {cust_id}, terima kasih atas kepercayaan Anda telah bersama kami selama "
                f"{customer.tenure} bulan. Sebagai bentuk apresiasi loyalitas Anda, kami ingin memberikan penawaran istimewa "
                f"eksklusif '{selected_perk.name}'. Melalui program ini, Anda berhak menikmati {selected_perk.description} "
                f"tanpa ada biaya tambahan di awal. Kami ingin memastikan pengalaman telekomunikasi Anda selalu nyaman dan bebas kendala. "
                f"Boleh kami bantu aktifkan paket apresiasi ini sekarang?"
            )

        if not diagnostic.is_at_risk or sim_res["relative_drop_pct"] >= 25.0:
            confidence = "HIGH"
        elif sim_res["relative_drop_pct"] >= 10.0:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        return RetentionPlan(
            root_cause_diagnosis=root_cause,
            recommended_package_name=selected_perk.name,
            incentive_cost_usd=selected_perk.cost_usd,
            simulated_churn_prob=sim_res["simulated_churn_prob"],
            risk_reduction_pct=sim_res["relative_drop_pct"],
            projected_net_value_usd=roi_res["projected_net_value_usd"],
            outreach_script=outreach_script,
            confidence_level=confidence,
            generation_source="HEURISTIC_FALLBACK",
            selected_perk_id=selected_perk.perk_id,
            is_observational_proxy=True,
        )
