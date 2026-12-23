"""
Agent Service Orchestrator for Telco Churn Intelligent Retention Platform.
Orchestrates PydanticAI Agent with deterministic tool calling, programmatic
output validation, PII masking, isolated credential handling, and offline fallback.
"""

from dataclasses import dataclass, field
import hashlib
import logging
import math
import os
from typing import Any, Optional
from dotenv import load_dotenv

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

from src.services.agent_tools import (
    calculate_retention_roi as tools_calculate_retention_roi,
    get_eligible_retention_offers as tools_get_eligible_retention_offers,
    simulate_churn_impact as tools_simulate_churn_impact,
)
from src.services.fallback_engine import HeuristicRetentionEngine
from src.services.schemas import CustomerDiagnostic, CustomerProfile, RetentionPlan
from src.services.shap_service import get_shap_service

load_dotenv()
logger = logging.getLogger(__name__)


def mask_customer_id(customer_id: Optional[str]) -> str:
    """Deterministically anonymizes a customer ID before external LLM prompts (NFR-3)."""
    digest = hashlib.sha256((customer_id or "UNKNOWN").encode("utf-8")).hexdigest()[:6].upper()
    return f"CUST-ANON-{digest}"


def _resolve_secret(key_name: str, passed_val: Optional[str] = None) -> Optional[str]:
    """
    Safely resolves API credentials from explicit argument, OS environment,
    or Streamlit Cloud secrets (st.secrets) WITHOUT mutating os.environ.
    """
    if passed_val and not str(passed_val).startswith("your_"):
        cleaned = str(passed_val).strip()
        if cleaned:
            return cleaned

    # 1. Check os.environ (read-only)
    env_val = os.getenv(key_name)
    if env_val and not str(env_val).startswith("your_"):
        cleaned = str(env_val).strip()
        if cleaned:
            return cleaned

    # 2. Check Streamlit Cloud secrets (st.secrets) without writing back to os.environ
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            try:
                # Direct match: st.secrets["GEMINI_API_KEY"]
                if key_name in st.secrets:
                    val = str(st.secrets[key_name]).strip()
                    if val and not val.startswith("your_"):
                        return val

                # Lowercase match: st.secrets["gemini_api_key"]
                key_lower = key_name.lower()
                if key_lower in st.secrets:
                    val = str(st.secrets[key_lower]).strip()
                    if val and not val.startswith("your_"):
                        return val

                # Section match: st.secrets["gemini"]["api_key"]
                section = "gemini" if "GEMINI" in key_name else "openrouter"
                if section in st.secrets and isinstance(st.secrets[section], dict):
                    val = str(st.secrets[section].get("api_key", "")).strip()
                    if val and not val.startswith("your_"):
                        return val
            except Exception:
                pass
    except Exception:
        pass

    return None


def _dedupe_models(candidates: list[Optional[str]]) -> list[str]:
    ladder: list[str] = []
    for candidate in candidates:
        if candidate is None:
            continue
        cleaned = str(candidate).strip()
        if cleaned and cleaned not in ladder:
            ladder.append(cleaned)
    return ladder


def _build_gemini_ladder() -> list[str]:
    """Builds deduplicated active Gemini model ladder prioritizing GEMINI_MODEL."""
    return _dedupe_models([
        os.getenv("GEMINI_MODEL"),
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-flash-latest",
    ])


# Model Fallback Hierarchy (Free Tier on OpenRouter)
DEFAULT_MODEL_LADDER = _dedupe_models([
    os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    "openrouter/free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
])

# Google Gemini Active Models Ladder (Production-ready)
DEFAULT_GEMINI_LADDER = _build_gemini_ladder()

_CONTRACT_MIGRATION_KEYWORDS = (
    "contract migration",
    "kontrak 1 tahun",
    "kontrak bulanan",
    "migrasi kontrak",
    "downgrade kontrak",
    "month-to-month",
)
_INTERNET_ADDON_KEYWORDS = (
    "tech support",
    "security",
    "device protection",
)
_INTERNET_ADDON_PERK_IDS = frozenset({"PERK-TECH-SEC-BUNDLE", "PERK-DEVICE-PROTECT"})

SYSTEM_PROMPT = """Anda adalah "Telco Retention Copilot", asisten AI strategis tingkat eksekutif untuk tim Customer Success PT Telekomunikasi.
Tugas Anda adalah merumuskan rencana retensi presisi untuk pelanggan yang teridentifikasi berisiko churn.

ATURAN BISNIS & GUARDRAILS WAJIB (PELANGGARAN AKAN MENGAKIBATKAN REJEKSI SISTEM):
1. ANGGARAN KETAT: Total biaya penawaran (incentive_cost_usd) WAJIB berada di rentang $0.00 hingga $20.00. Anda dilarang memberikan diskon atau insentif yang melebihi pagu ini.
2. DETERMINISTIK & DATA-DRIVEN: Untuk pelanggan berisiko yang menerima penawaran berbiaya, Anda WAJIB memanggil tool `get_eligible_retention_offers`, `simulate_churn_impact`, dan `calculate_retention_roi` sebelum menyimpulkan rekomendasi paket. JANGAN MENEBAK angka probabilitas atau ROI!
3. PROXY OBSERVASIONAL: Hasil `simulate_churn_impact` adalah proxy kontrafaktual observasional dari model ML, bukan efek kausal yang dijamin secara mutlak.
4. KELAYAKAN PAKET & TARGET SHAP: Rencana intervensi harus secara langsung mengatasi faktor risiko teratas (top risk drivers) dari analisis SHAP pelanggan. JANGAN PERNAH menawarkan migrasi atau downgrade kontrak kepada pelanggan yang sudah terikat kontrak 1 tahun atau 2 tahun. JANGAN PERNAH menawarkan add-on internet (Tech Support, Online Security, Device Protection) kepada pelanggan tanpa layanan internet (`InternetService = No`).
5. NASKAH KOMUNIKASI & BAHASA: Tuliskan `outreach_script` dan `root_cause_diagnosis` seluruhnya dalam Bahasa Indonesia yang santun, personal, dan empatik. Naskah `outreach_script` DILARANG keras mengandung kata "churn" atau "berhenti berlangganan".
6. OUTPUT TERSTRUKTUR: Kembalikan respon akhir yang mematuhi skema RetentionPlan secara eksak.
"""


@dataclass
class RetentionDeps:
    """
    Dependency injection container for PydanticAI Agent.
    Provides customer context, diagnostic explainability factors, and tool call
    audit history to tools and output validators via RunContext.
    """
    customer: CustomerProfile
    diagnostic: CustomerDiagnostic
    called_tools: list[str] = field(default_factory=list)
    simulation_history: list[dict[str, Any]] = field(default_factory=list)
    roi_history: list[dict[str, Any]] = field(default_factory=list)
    eligible_offers: list[dict[str, Any]] = field(default_factory=list)


def create_retention_agent(model: Any = None) -> Agent[RetentionDeps, RetentionPlan]:
    """
    Factory function creating a PydanticAI Agent configured with deterministic
    retention engineering tools, programmatic output validation, and typed RetentionPlan output.
    """
    agent: Agent[RetentionDeps, RetentionPlan] = Agent(
        model=model,
        output_type=RetentionPlan,
        deps_type=RetentionDeps,
        system_prompt=SYSTEM_PROMPT,
        retries=2,
    )

    @agent.tool
    def get_eligible_retention_offers(ctx: RunContext[RetentionDeps]) -> list[dict[str, Any]]:
        """
        Mengambil katalog penawaran retensi yang telah disetujui perusahaan dengan pagu biaya <= $20.00.
        Menyaring penawaran yang relevan dan kompatibel dengan profil pelanggan saat ini.
        """
        ctx.deps.called_tools.append("get_eligible_retention_offers")
        offers = tools_get_eligible_retention_offers(ctx.deps.customer)
        dumped = [o.model_dump() for o in offers]
        ctx.deps.eligible_offers = dumped
        return dumped

    @agent.tool
    def simulate_churn_impact(
        ctx: RunContext[RetentionDeps],
        feature_modifications: dict[str, Any],
    ) -> dict[str, float]:
        """
        Menjalankan pipeline Machine Learning LightGBM asli untuk menghitung probabilitas churn baru
        jika fitur pelanggan dimodifikasi (observational counterfactual proxy).
        """
        ctx.deps.called_tools.append("simulate_churn_impact")
        try:
            res = tools_simulate_churn_impact(ctx.deps.customer, feature_modifications)
        except ValueError as exc:
            raise ModelRetry(
                f"Modifikasi fitur tidak valid terhadap profil pelanggan: {exc}"
            ) from exc
        ctx.deps.simulation_history.append({
            "feature_modifications": dict(feature_modifications or {}),
            **res,
        })
        return res

    @agent.tool
    def calculate_retention_roi(
        ctx: RunContext[RetentionDeps],
        incentive_cost: float,
        new_prob: float,
        monthly_charges: Optional[float] = None,
        current_prob: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Menghitung return-on-investment finansial retensi (Expected Net Profit) berdasarkan unit economics telco.
        Total biaya penawaran insentif (incentive_cost) WAJIB berada di rentang $0.00 hingga $20.00.
        """
        cost = float(incentive_cost)
        if not math.isfinite(cost) or cost < 0.0 or cost > 20.00:
            raise ModelRetry(
                "Biaya insentif harus berada di rentang $0.00 hingga $20.00. Pilih paket dalam pagu anggaran."
            )

        m_charges = monthly_charges if monthly_charges is not None else ctx.deps.customer.MonthlyCharges
        c_prob = current_prob if current_prob is not None else ctx.deps.diagnostic.baseline_churn_prob
        try:
            res = tools_calculate_retention_roi(
                monthly_charges=m_charges,
                current_prob=c_prob,
                new_prob=float(new_prob),
                incentive_cost=cost,
            )
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc

        ctx.deps.called_tools.append("calculate_retention_roi")
        ctx.deps.roi_history.append({
            "monthly_charges": float(m_charges),
            "current_prob": float(c_prob),
            "new_prob": float(new_prob),
            "incentive_cost": cost,
            **res,
        })
        return res

    @agent.output_validator
    def validate_retention_plan(
        ctx: RunContext[RetentionDeps],
        output: RetentionPlan,
    ) -> RetentionPlan:
        """
        Enforces strict business eligibility and anti-hallucination grounding
        by cross-checking the final RetentionPlan against customer attributes
        and recorded tool call outputs.
        """
        pkg_lower = output.recommended_package_name.lower()

        # 1. Prevent contract migration/downgrade for already-contracted customers
        if ctx.deps.customer.Contract in ("One year", "Two year"):
            if output.selected_perk_id == "PERK-CONTRACT-MIGRATE" or any(
                kw in pkg_lower for kw in _CONTRACT_MIGRATION_KEYWORDS
            ):
                raise ModelRetry(
                    "Pelanggan sudah memiliki kontrak jangka panjang (One year/Two year). "
                    "Dilarang menawarkan migrasi atau downgrade kontrak; pilih paket lain yang memenuhi syarat."
                )

        # 2. Prevent internet add-on bundles for customers without internet service
        if ctx.deps.customer.InternetService == "No":
            if output.selected_perk_id in _INTERNET_ADDON_PERK_IDS or any(
                kw in pkg_lower for kw in _INTERNET_ADDON_KEYWORDS
            ):
                raise ModelRetry(
                    "Pelanggan tidak memiliki layanan internet (InternetService='No'). "
                    "Dilarang menawarkan add-on internet seperti Tech Support, Security, atau Device Protection."
                )

        # 3. Require deterministic tool grounding for paid interventions on at-risk customers
        if ctx.deps.diagnostic.is_at_risk and output.incentive_cost_usd > 0:
            if "simulate_churn_impact" not in ctx.deps.called_tools:
                raise ModelRetry(
                    "Anda wajib memanggil tool `simulate_churn_impact` sebelum mengusulkan intervensi berbiaya."
                )
            if "calculate_retention_roi" not in ctx.deps.called_tools:
                raise ModelRetry(
                    "Anda wajib memanggil tool `calculate_retention_roi` sebelum mengusulkan intervensi berbiaya."
                )

            sim_matches = any(
                round(abs(output.simulated_churn_prob - float(entry["simulated_churn_prob"])), 6) <= 0.02
                for entry in ctx.deps.simulation_history
            )
            if not sim_matches:
                recorded_probs = [entry["simulated_churn_prob"] for entry in ctx.deps.simulation_history]
                raise ModelRetry(
                    f"Nilai simulated_churn_prob ({output.simulated_churn_prob:.4f}) tidak cocok dengan hasil "
                    f"tool `simulate_churn_impact` ({recorded_probs}). Gunakan hasil simulasi aktual."
                )

            roi_matches = any(
                round(abs(output.projected_net_value_usd - float(entry["projected_net_value_usd"])), 6) <= 2.0
                for entry in ctx.deps.roi_history
            )
            if not roi_matches:
                recorded_rois = [entry["projected_net_value_usd"] for entry in ctx.deps.roi_history]
                raise ModelRetry(
                    f"Nilai projected_net_value_usd (${output.projected_net_value_usd:.2f}) tidak cocok dengan hasil "
                    f"tool `calculate_retention_roi` ({recorded_rois}). Gunakan hasil ROI aktual."
                )

        if not output.is_observational_proxy:
            output = output.model_copy(update={"is_observational_proxy": True})

        return output

    return agent


class AgentService:
    """
    Manages PydanticAI multi-tier LLM interaction with cross-provider resilience,
    instance-isolated API keys, and zero-downtime heuristic fallback.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_ladder: Optional[list[str]] = None,
        force_fallback: bool = False,
    ):
        self.force_fallback = force_fallback
        self.model_ladder_override = list(model_ladder) if model_ladder is not None else None
        self._explicit_api_key: Optional[str] = api_key
        self.heuristic_engine = HeuristicRetentionEngine()
        self.shap_service = get_shap_service()
        self.agent = create_retention_agent()
        self.refresh_keys(api_key=api_key, model_ladder=model_ladder)

    def refresh_keys(
        self,
        api_key: Optional[str] = None,
        model_ladder: Optional[list[str]] = None,
    ) -> None:
        """
        Dynamically resolves credentials into instance attributes only.
        Never mutates os.environ so multiple AgentService instances remain isolated.
        """
        if api_key is not None:
            self._explicit_api_key = api_key

        if self.force_fallback:
            self.api_provider = "none"
            self.api_key = None
            self.gemini_api_key = None
            self.openrouter_api_key = None
            self.model_ladder = []
            return

        self.gemini_api_key = _resolve_secret("GEMINI_API_KEY")
        self.openrouter_api_key = _resolve_secret("OPENROUTER_API_KEY")

        explicit_provider: Optional[str] = None
        if self._explicit_api_key and not str(self._explicit_api_key).startswith("your_"):
            cleaned_explicit = str(self._explicit_api_key).strip()
            if cleaned_explicit:
                if cleaned_explicit.startswith("sk-or-") or cleaned_explicit.startswith("sk-"):
                    self.openrouter_api_key = cleaned_explicit
                    explicit_provider = "openrouter"
                else:
                    self.gemini_api_key = cleaned_explicit
                    explicit_provider = "gemini"

        if explicit_provider == "gemini" and self.gemini_api_key:
            self.api_provider = "gemini"
            self.api_key = self.gemini_api_key
            self.model_ladder = list(model_ladder or self.model_ladder_override or DEFAULT_GEMINI_LADDER)
        elif explicit_provider == "openrouter" and self.openrouter_api_key:
            self.api_provider = "openrouter"
            self.api_key = self.openrouter_api_key
            self.model_ladder = list(model_ladder or self.model_ladder_override or DEFAULT_MODEL_LADDER)
        elif self.gemini_api_key and not self.gemini_api_key.startswith("your_"):
            self.api_provider = "gemini"
            self.api_key = self.gemini_api_key
            self.model_ladder = list(model_ladder or self.model_ladder_override or DEFAULT_GEMINI_LADDER)
        elif self.openrouter_api_key and not self.openrouter_api_key.startswith("your_"):
            self.api_provider = "openrouter"
            self.api_key = self.openrouter_api_key
            self.model_ladder = list(model_ladder or self.model_ladder_override or DEFAULT_MODEL_LADDER)
        else:
            self.api_provider = "none"
            self.api_key = None
            self.model_ladder = []

    def _refresh_keys(
        self,
        api_key: Optional[str] = None,
        model_ladder: Optional[list[str]] = None,
    ) -> None:
        """Backward-compatible alias for refresh_keys."""
        self.refresh_keys(api_key=api_key, model_ladder=model_ladder)

    def _get_client(self) -> Optional[Any]:
        """
        Backward-compatible inspection method for UI connection badges.
        Returns the active model instance if an API key is present.
        """
        self.refresh_keys()
        if self.force_fallback or not self.api_key or self.api_key.startswith("your_"):
            return None
        return self._build_model_instance(self.model_ladder[0]) if self.model_ladder else None

    def _build_model_instance(
        self,
        model_name: str,
        provider: Optional[str] = None,
    ) -> Optional[Any]:
        """Creates a provider-backed model instance for PydanticAI."""
        active_provider = provider or self.api_provider
        if self.force_fallback:
            return None

        try:
            if active_provider == "gemini" and self.gemini_api_key:
                p = GoogleProvider(api_key=self.gemini_api_key)
                return GoogleModel(model_name, provider=p)
            elif active_provider == "openrouter" and self.openrouter_api_key:
                p = OpenRouterProvider(api_key=self.openrouter_api_key)
                return OpenRouterModel(model_name, provider=p)
            return None
        except Exception as e:
            logger.warning(f"Failed to create model instance for {model_name} ({active_provider}): {e}")
            return None

    def generate_retention_plan(
        self,
        customer: CustomerProfile,
        diagnostic: Optional[CustomerDiagnostic] = None,
    ) -> RetentionPlan:
        """
        Generates retention plan by querying LLM ladder via PydanticAI Agent with tool calling,
        falling back across providers and seamlessly to HeuristicRetentionEngine if all fail.
        """
        if diagnostic is None:
            diagnostic = self.shap_service.explain_customer(customer)

        self._refresh_keys()
        if self.force_fallback or not self.api_key or self.api_key.startswith("your_"):
            logger.info("API Key not set, invalid, or offline mode forced. Using HeuristicRetentionEngine.")
            return self.heuristic_engine.generate_plan(customer, diagnostic)

        masked_id = mask_customer_id(customer.customer_id)

        # Build detailed user prompt with masked customer ID (NFR-3)
        top_risks = [
            f"- {r.feature_name} ({r.feature_value}): {r.human_explanation} (SHAP: +{r.shap_value:.4f})"
            for r in diagnostic.top_risk_drivers
        ]
        top_anchors = [
            f"- {a.feature_name} ({a.feature_value}): {a.human_explanation} (SHAP: {a.shap_value:.4f})"
            for a in diagnostic.top_retention_anchors
        ]

        user_prompt = f"""PROFIL PELANGGAN:
- ID Pelanggan (Disamarkan): {masked_id}
- Masa Langganan: {customer.tenure} bulan
- Tagihan Bulanan: ${customer.MonthlyCharges:.2f}
- Jenis Kontrak: {customer.Contract}
- Internet Service: {customer.InternetService}
- Tech Support: {customer.TechSupport}
- Online Security: {customer.OnlineSecurity}
- Device Protection: {customer.DeviceProtection}
- Metode Pembayaran: {customer.PaymentMethod}

DIAGNOSTIK RISIKO:
- Probabilitas Churn Baseline: {diagnostic.baseline_churn_prob:.4f} (Threshold Bisnis: {diagnostic.decision_threshold:.2f})
- Status Risiko: {'BERISIKO CHURN' if diagnostic.is_at_risk else 'AMAN / AMBANG RENDAH'}

FAKTOR PENDORONG RISIKO UTAMA (TOP SHAP RISK DRIVERS):
{chr(10).join(top_risks)}

FAKTOR PELINDUNG UTAMA (TOP SHAP RETENTION ANCHORS):
{chr(10).join(top_anchors)}

INSTRUKSI EKSEKUTIF:
1. Panggil `get_eligible_retention_offers` untuk melihat opsi paket retensi yang disetujui. JANGAN PERNAH menawarkan migrasi/downgrade kontrak jika pelanggan sudah memiliki kontrak 1 tahun atau 2 tahun, dan JANGAN menawarkan add-on internet jika `InternetService` bernilai `No`.
2. Pilih paket yang paling tepat mengatasi pemicu risiko teratas. Jika pelanggan berisiko rendah, prioritaskan program apresiasi loyalitas ($0.00).
3. Panggil `simulate_churn_impact` untuk menguji paket tersebut pada pipeline ML (ingat: ini adalah proxy kontrafaktual observasional, bukan efek kausal mutlak).
4. Panggil `calculate_retention_roi` untuk memverifikasi keuntungan finansial.
5. Kembalikan respons terstruktur sesuai skema RetentionPlan. Seluruh diagnosis dan naskah outreach wajib dalam Bahasa Indonesia yang santun dan empatik, tanpa kata "churn" atau "berhenti berlangganan" pada `outreach_script`.
"""

        # 1. Primary Provider Ladder
        for model_name in self.model_ladder:
            try:
                model_inst = self._build_model_instance(model_name, provider=self.api_provider)
                if model_inst is None:
                    continue

                logger.info(f"Invoking PydanticAI Agent with primary model: {model_name} ({self.api_provider})")
                deps = RetentionDeps(customer=customer, diagnostic=diagnostic)
                result = self.agent.run_sync(
                    user_prompt,
                    deps=deps,
                    model=model_inst,
                )

                plan: RetentionPlan = result.output
                source_tag = f"{self.api_provider.upper()}_AGENT"
                updates: dict[str, Any] = {}
                if plan.generation_source != source_tag:
                    updates["generation_source"] = source_tag
                if not plan.is_observational_proxy:
                    updates["is_observational_proxy"] = True
                if updates:
                    plan = plan.model_copy(update=updates)

                return plan

            except Exception as e:
                logger.warning(
                    f"Error running PydanticAI Agent with model '{model_name}': {e}. "
                    "Proceeding to next model in ladder."
                )
                continue

        # 2. Secondary Provider Failover (Gemini -> OpenRouter)
        if self.api_provider == "gemini" and self.openrouter_api_key and not self.openrouter_api_key.startswith("your_"):
            for or_model in DEFAULT_MODEL_LADDER:
                try:
                    logger.info(f"Failing over to OpenRouter secondary model: {or_model}")
                    or_inst = self._build_model_instance(or_model, provider="openrouter")
                    if or_inst is None:
                        continue
                    deps = RetentionDeps(customer=customer, diagnostic=diagnostic)
                    result = self.agent.run_sync(user_prompt, deps=deps, model=or_inst)
                    plan = result.output
                    updates = {}
                    if plan.generation_source != "OPENROUTER_AGENT":
                        updates["generation_source"] = "OPENROUTER_AGENT"
                    if not plan.is_observational_proxy:
                        updates["is_observational_proxy"] = True
                    if updates:
                        plan = plan.model_copy(update=updates)
                    return plan
                except Exception as e_or:
                    logger.warning(f"Error failover OpenRouter '{or_model}': {e_or}")
                    continue

        logger.warning(
            "All configured LLM models failed or were rate-limited. "
            "Falling back seamlessly to HeuristicRetentionEngine."
        )
        return self.heuristic_engine.generate_plan(customer, diagnostic)
