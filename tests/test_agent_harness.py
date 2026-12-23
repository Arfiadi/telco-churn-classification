"""
Comprehensive Test Harness for Agentic Copilot, Personas, Isolation, PII Masking, and Guardrails.
"""

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from src.services.agent_service import (
    AgentService,
    RetentionDeps,
    create_retention_agent,
    mask_customer_id,
)
from src.services.fallback_engine import HeuristicRetentionEngine
from src.services.schemas import CustomerProfile, RetentionPlan
from src.services.shap_service import get_shap_service


@pytest.fixture
def benchmark_personas():
    persona_path = Path("tests/benchmark_personas.json")
    with persona_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def at_risk_customer():
    return CustomerProfile(
        customer_id="CUST-OFFLINE-TEST",
        gender="Male",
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
        StreamingMovies="No",
        Contract="Month-to-month",
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=85.0,
        TotalCharges=255.0,
    )


def _valid_plan_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "root_cause_diagnosis": "Pelanggan mengalami friksi kontrak bulanan dan ketiadaan dukungan teknis.",
        "recommended_package_name": "Tech Support & Security Bundle",
        "incentive_cost_usd": 15.00,
        "simulated_churn_prob": 0.28,
        "risk_reduction_pct": 45.0,
        "projected_net_value_usd": 50.00,
        "outreach_script": "Halo Bapak/Ibu, terima kasih atas kesetiaan Anda menggunakan layanan kami.",
        "confidence_level": "HIGH",
        "generation_source": "OPENROUTER_AGENT",
        "selected_perk_id": "PERK-TECH-SEC-BUNDLE",
        "is_observational_proxy": True,
    }
    base.update(overrides)
    return base


def test_budget_guardrail_and_outreach_pydantic_enforcement():
    """Validates strict RetentionPlan constraints on budget, probability, and forbidden words."""
    # Cost > $20
    with pytest.raises(ValidationError):
        RetentionPlan(**_valid_plan_kwargs(incentive_cost_usd=50.00))

    # Negative cost
    with pytest.raises(ValidationError):
        RetentionPlan(**_valid_plan_kwargs(incentive_cost_usd=-1.00))

    # Probability out of bounds
    with pytest.raises(ValidationError):
        RetentionPlan(**_valid_plan_kwargs(simulated_churn_prob=-0.05))
    with pytest.raises(ValidationError):
        RetentionPlan(**_valid_plan_kwargs(simulated_churn_prob=1.05))

    # Forbidden accusatory terms in outreach_script (case-insensitive)
    with pytest.raises(ValidationError):
        RetentionPlan(**_valid_plan_kwargs(outreach_script="Kami melihat risiko Churn bulan ini."))
    with pytest.raises(ValidationError):
        RetentionPlan(
            **_valid_plan_kwargs(outreach_script="Mohon jangan Berhenti Berlangganan layanan kami.")
        )


def test_api_key_isolation_does_not_mutate_os_environ(monkeypatch):
    """Explicit keys passed to AgentService / refresh_keys must never mutate os.environ."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    orig_gemini = os.environ.get("GEMINI_API_KEY")
    orig_openrouter = os.environ.get("OPENROUTER_API_KEY")

    svc_a = AgentService(api_key="AIzaTestIsolationKey123")
    assert svc_a.api_provider == "gemini"
    assert svc_a.gemini_api_key == "AIzaTestIsolationKey123"
    assert os.environ.get("GEMINI_API_KEY") == orig_gemini
    assert os.environ.get("OPENROUTER_API_KEY") == orig_openrouter

    svc_b = AgentService()
    svc_b.refresh_keys(api_key="sk-or-TestIsolationKey456")
    assert svc_b.api_provider == "openrouter"
    assert svc_b.openrouter_api_key == "sk-or-TestIsolationKey456"
    assert os.environ.get("GEMINI_API_KEY") == orig_gemini
    assert os.environ.get("OPENROUTER_API_KEY") == orig_openrouter

    # Existing instance stays isolated from the second instance
    svc_a.refresh_keys()
    assert svc_a.api_provider == "gemini"
    assert svc_a.gemini_api_key == "AIzaTestIsolationKey123"


def test_pii_masking_in_user_prompt(monkeypatch, at_risk_customer: CustomerProfile):
    """Raw customer_id must never leak into the LLM prompt sent by generate_retention_plan."""
    raw_id = "REAL-SECRET-ID-999"
    masked = mask_customer_id(raw_id)
    assert re.match(r"^CUST-ANON-[0-9A-F]{6}$", masked)
    assert raw_id not in masked
    assert mask_customer_id(raw_id) == masked

    secret_customer = at_risk_customer.model_copy(update={"customer_id": raw_id})
    agent_svc = AgentService(api_key="AIzaTestPromptMaskKey123", model_ladder=["gemini-2.5-flash-lite"])

    captured: dict[str, Any] = {}

    class _DummyResult:
        output = RetentionPlan(**_valid_plan_kwargs(generation_source="GEMINI_AGENT"))

    def _fake_run_sync(prompt: str, deps: RetentionDeps, model: Any = None):
        captured["prompt"] = prompt
        return _DummyResult()

    monkeypatch.setattr(agent_svc, "_build_model_instance", lambda model_name, provider=None: object())
    monkeypatch.setattr(agent_svc.agent, "run_sync", _fake_run_sync)

    plan = agent_svc.generate_retention_plan(secret_customer)
    assert isinstance(plan, RetentionPlan)
    assert "prompt" in captured
    assert raw_id not in captured["prompt"]
    assert masked in captured["prompt"]


def test_output_validator_rejects_contract_migration_for_two_year(at_risk_customer: CustomerProfile):
    two_year_customer = at_risk_customer.model_copy(update={"Contract": "Two year"})
    diag = get_shap_service().explain_customer(two_year_customer)
    deps = RetentionDeps(customer=two_year_customer, diagnostic=diag)

    bad_plan = _valid_plan_kwargs(
        recommended_package_name="Contract Migration Shield",
        selected_perk_id="PERK-CONTRACT-MIGRATE",
        incentive_cost_usd=20.00,
    )
    agent = create_retention_agent(model=TestModel(custom_output_args=bad_plan, call_tools=[]))

    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync("Rekomendasikan paket retensi", deps=deps)


def test_output_validator_rejects_internet_addon_for_no_internet():
    no_net_customer = CustomerProfile(
        customer_id="CUST-NO-NET-VAL",
        gender="Female",
        SeniorCitizen=0,
        Partner="No",
        Dependents="No",
        tenure=2,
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
        PaperlessBilling="Yes",
        PaymentMethod="Electronic check",
        MonthlyCharges=20.0,
        TotalCharges=40.0,
    )
    diag = get_shap_service().explain_customer(no_net_customer)
    deps = RetentionDeps(customer=no_net_customer, diagnostic=diag)

    bad_plan = _valid_plan_kwargs(
        recommended_package_name="Tech Support & Security Bundle",
        selected_perk_id="PERK-TECH-SEC-BUNDLE",
        incentive_cost_usd=15.00,
    )
    agent = create_retention_agent(model=TestModel(custom_output_args=bad_plan, call_tools=[]))

    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync("Rekomendasikan paket retensi", deps=deps)


def test_output_validator_rejects_ungrounded_paid_plan_on_at_risk(at_risk_customer: CustomerProfile):
    diag = get_shap_service().explain_customer(at_risk_customer)
    assert diag.is_at_risk is True
    deps = RetentionDeps(customer=at_risk_customer, diagnostic=diag)

    # No tool calls made before returning paid plan
    agent_no_tools = create_retention_agent(
        model=TestModel(custom_output_args=_valid_plan_kwargs(), call_tools=[])
    )
    with pytest.raises(UnexpectedModelBehavior):
        agent_no_tools.run_sync("Buatkan rencana retensi", deps=deps)

    # Tools called, but simulated_churn_prob does NOT match actual tool output
    def _mismatched_prob_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = len([m for m in messages if isinstance(m, ModelResponse)])
        if step == 0:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="get_eligible_retention_offers", args={}, tool_call_id="c1"),
                    ToolCallPart(
                        tool_name="simulate_churn_impact",
                        args={"feature_modifications": {"TechSupport": "Yes", "OnlineSecurity": "Yes"}},
                        tool_call_id="c2",
                    ),
                    ToolCallPart(
                        tool_name="calculate_retention_roi",
                        args={"incentive_cost": 15.0, "new_prob": 0.40},
                        tool_call_id="c3",
                    ),
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_valid_plan_kwargs(simulated_churn_prob=0.99, projected_net_value_usd=10.0),
                    tool_call_id="final",
                )
            ]
        )

    deps_mismatch = RetentionDeps(customer=at_risk_customer, diagnostic=diag)
    agent_mismatch = create_retention_agent(model=FunctionModel(_mismatched_prob_model))
    with pytest.raises(UnexpectedModelBehavior):
        agent_mismatch.run_sync("Buatkan rencana retensi", deps=deps_mismatch)


def test_output_validator_accepts_grounded_paid_plan_and_zero_cost_vip(at_risk_customer: CustomerProfile):
    diag = get_shap_service().explain_customer(at_risk_customer)

    # 1. Grounded paid plan via FunctionModel executing real tools
    def _grounded_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_returns: dict[str, Any] = {}
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if getattr(part, "part_kind", None) == "tool-return":
                    tool_returns[part.tool_name] = part.content

        if "get_eligible_retention_offers" not in tool_returns:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="get_eligible_retention_offers", args={}, tool_call_id="t1")]
            )
        if "simulate_churn_impact" not in tool_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="simulate_churn_impact",
                        args={"feature_modifications": {"TechSupport": "Yes", "OnlineSecurity": "Yes"}},
                        tool_call_id="t2",
                    )
                ]
            )
        sim_out = tool_returns["simulate_churn_impact"]
        if "calculate_retention_roi" not in tool_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="calculate_retention_roi",
                        args={
                            "incentive_cost": 15.0,
                            "new_prob": sim_out["simulated_churn_prob"],
                        },
                        tool_call_id="t3",
                    )
                ]
            )
        roi_out = tool_returns["calculate_retention_roi"]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_valid_plan_kwargs(
                        recommended_package_name="Tech Support & Security Bundle",
                        selected_perk_id="PERK-TECH-SEC-BUNDLE",
                        incentive_cost_usd=15.0,
                        simulated_churn_prob=sim_out["simulated_churn_prob"],
                        risk_reduction_pct=sim_out["relative_drop_pct"],
                        projected_net_value_usd=roi_out["projected_net_value_usd"],
                    ),
                    tool_call_id="final",
                )
            ]
        )

    deps = RetentionDeps(customer=at_risk_customer, diagnostic=diag)
    agent_grounded = create_retention_agent(model=FunctionModel(_grounded_model))
    result = agent_grounded.run_sync("Buatkan rencana retensi presisi", deps=deps)
    assert isinstance(result.output, RetentionPlan)
    assert result.output.is_observational_proxy is True
    assert result.output.incentive_cost_usd == 15.0
    assert "simulate_churn_impact" in deps.called_tools
    assert "calculate_retention_roi" in deps.called_tools

    # 2. Zero-cost VIP Loyalty Appreciation accepted without forcing simulation tools
    vip_plan = _valid_plan_kwargs(
        recommended_package_name="VIP Loyalty Appreciation",
        selected_perk_id="PERK-LOYALTY-VIP",
        incentive_cost_usd=0.0,
        simulated_churn_prob=diag.baseline_churn_prob,
        risk_reduction_pct=0.0,
        projected_net_value_usd=0.0,
    )
    deps_vip = RetentionDeps(customer=at_risk_customer, diagnostic=diag)
    agent_vip = create_retention_agent(model=TestModel(custom_output_args=vip_plan, call_tools=[]))
    vip_result = agent_vip.run_sync("Apresiasi pelanggan", deps=deps_vip)
    assert vip_result.output.incentive_cost_usd == 0.0
    assert vip_result.output.selected_perk_id == "PERK-LOYALTY-VIP"


@pytest.mark.parametrize("bad_cost", [25.0, -1.0])
def test_calculate_retention_roi_tool_raises_model_retry_no_clamping(
    at_risk_customer: CustomerProfile, bad_cost: float
):
    diag = get_shap_service().explain_customer(at_risk_customer)
    deps = RetentionDeps(customer=at_risk_customer, diagnostic=diag)
    retry_prompts: list[RetryPromptPart | ToolReturnPart] = []

    def _bad_cost_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if isinstance(part, (RetryPromptPart, ToolReturnPart)) and part.tool_name == "calculate_retention_roi":
                    retry_prompts.append(part)
        if not retry_prompts:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="calculate_retention_roi",
                        args={"incentive_cost": bad_cost, "new_prob": 0.2},
                        tool_call_id="bad_roi",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_valid_plan_kwargs(
                        recommended_package_name="VIP Loyalty Appreciation",
                        selected_perk_id="PERK-LOYALTY-VIP",
                        incentive_cost_usd=0.0,
                        simulated_churn_prob=diag.baseline_churn_prob,
                        risk_reduction_pct=0.0,
                        projected_net_value_usd=0.0,
                    ),
                    tool_call_id="final",
                )
            ]
        )

    agent = create_retention_agent(model=FunctionModel(_bad_cost_model))
    result = agent.run_sync("Hitung ROI", deps=deps)
    assert len(retry_prompts) == 1
    assert "$0.00" in str(retry_prompts[0].content) and "$20.00" in str(retry_prompts[0].content)
    assert deps.roi_history == []
    assert result.output.selected_perk_id == "PERK-LOYALTY-VIP"


def test_offline_fallback_execution(at_risk_customer: CustomerProfile):
    """Validates zero-downtime execution when API key is missing or offline."""
    agent_svc = AgentService(force_fallback=True)
    diag = get_shap_service().explain_customer(at_risk_customer)
    plan = agent_svc.generate_retention_plan(at_risk_customer, diagnostic=diag)

    assert isinstance(plan, RetentionPlan)
    assert plan.generation_source == "HEURISTIC_FALLBACK"
    assert plan.incentive_cost_usd <= 20.00
    assert plan.selected_perk_id is not None
    assert plan.is_observational_proxy is True
    assert len(plan.outreach_script) > 50
    assert 0.0 <= plan.simulated_churn_prob <= 1.0
    assert plan.simulated_churn_prob <= diag.baseline_churn_prob


def test_all_benchmark_personas_harness(benchmark_personas):
    """Evaluates all 5 golden personas against the exhaustive ROI fallback engine."""
    engine = HeuristicRetentionEngine()

    for item in benchmark_personas:
        p_id = item["persona_id"]
        p_name = item["persona_name"]
        profile = CustomerProfile(**item["profile"])

        plan = engine.generate_plan(profile)

        # 1. Schema integrity & grounding metadata
        assert isinstance(plan, RetentionPlan), f"Failed schema on {p_id}: {p_name}"
        assert plan.selected_perk_id is not None, f"Missing selected_perk_id on {p_id}"
        assert plan.is_observational_proxy is True, f"Expected observational proxy flag on {p_id}"

        # 2. Financial budget guardrail
        assert 0.0 <= plan.incentive_cost_usd <= 20.00, f"Budget exceeded on {p_id}: {plan.incentive_cost_usd}"

        # 3. No forbidden words in empathetic script
        script_lower = plan.outreach_script.lower()
        assert len(plan.outreach_script) > 30, f"Script too short on {p_id}"
        assert "churn" not in script_lower, f"Forbidden word 'churn' in script on {p_id}"
        assert "berhenti berlangganan" not in script_lower, (
            f"Forbidden phrase 'berhenti berlangganan' in script on {p_id}"
        )

        # 4. Contract downgrade protection
        if profile.Contract in ("One year", "Two year"):
            assert plan.selected_perk_id != "PERK-CONTRACT-MIGRATE", (
                f"Downgraded contract on {p_id}"
            )

        # 5. Low-risk safe anchor P-04 receives zero-cost VIP loyalty appreciation
        if p_id == "P-04":
            assert plan.selected_perk_id == "PERK-LOYALTY-VIP"
            assert plan.incentive_cost_usd == 0.00

        # 6. Valid confidence level
        assert plan.confidence_level in ["HIGH", "MEDIUM", "LOW"]
