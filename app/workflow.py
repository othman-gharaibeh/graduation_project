import logging
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import (
    CHECKPOINT_DATABASE,
    DEFAULT_MODEL_ID,
    INCIDENT_DATABASE,
    LORA_SCRIPT,
)
from app.diagnosis_agent import (
    DiagnosisResult,
    RETRAINABLE_CAUSES,
    build_explanation_chain,
    diagnose_with_rules_and_explanation,
    enforce_diagnosis_policy,
)
from app.diagnosis_baseline import diagnose_with_rules
from app.diagnosis_tools import collect_diagnosis_context
from app.incidents import IncidentStore
from app.model_config import model_registry
from app.monitoring import PredictionMonitor
from app.remediation import execute_allowlisted_action


logger = logging.getLogger(__name__)

VALID_SEVERITIES = frozenset({"critical", "warning", "info"})


class IncidentState(TypedDict, total=False):
    incident_id: str
    model_id: str
    alert_payload: Dict[str, Any]
    incident_type: Optional[str]
    severity: str
    root_cause: Optional[str]
    remediation_plan: Optional[str]
    evidence: Optional[list[str]]
    explanation: Optional[str]
    explanation_status: Optional[str]
    decision_source: Optional[str]
    tool_evidence: Optional[Dict[str, Any]]
    deployment_approved: bool
    current_status: str


# Explanation-only chain; never receives raw alert text and never decides cause/action.
explanation_chain = build_explanation_chain()


def _default_context_collector(model_id: str) -> dict[str, Any]:
    monitor = PredictionMonitor(INCIDENT_DATABASE) if INCIDENT_DATABASE.is_file() else None
    store = IncidentStore(INCIDENT_DATABASE) if INCIDENT_DATABASE.is_file() else None
    return collect_diagnosis_context(
        model_id,
        monitor=monitor,
        incident_store=store,
    )


context_collector: Callable[[str], dict[str, Any]] = _default_context_collector


def _model_id(state: IncidentState) -> str:
    model_id = state.get("model_id")
    if model_id is None:
        labels = state.get("alert_payload", {}).get("labels", {})
        model_id = (
            labels.get("model_id", DEFAULT_MODEL_ID)
            if isinstance(labels, dict)
            else DEFAULT_MODEL_ID
        )
    model_registry.get(model_id)
    return model_id


def _safe_severity(alert_payload: dict[str, Any]) -> str:
    labels = alert_payload.get("labels", {}) if isinstance(alert_payload, dict) else {}
    raw = labels.get("severity") if isinstance(labels, dict) else None
    if isinstance(raw, str) and raw.lower() in VALID_SEVERITIES:
        return raw.lower()
    return "warning"


def monitoring_agent(state: IncidentState) -> IncidentState:
    incident_id = state.get("incident_id")
    model_id = _model_id(state)
    tool_evidence = context_collector(model_id)
    rule_result = diagnose_with_rules(tool_evidence, model_id)
    severity = _safe_severity(state.get("alert_payload", {}))
    logger.info(
        "Rule monitoring analysis (incident=%s, model=%s, cause=%s, severity=%s)",
        incident_id,
        model_id,
        rule_result.cause,
        severity,
    )
    return {
        "model_id": model_id,
        "incident_type": rule_result.cause,
        "severity": severity,
        "tool_evidence": tool_evidence,
        "decision_source": "rules",
        "current_status": "analyzing",
    }


def root_cause_analyst(state: IncidentState) -> IncidentState:
    incident_id = state.get("incident_id")
    model_id = _model_id(state)
    tool_evidence = state.get("tool_evidence")
    if tool_evidence is None:
        tool_evidence = context_collector(model_id)

    diagnosis = diagnose_with_rules_and_explanation(
        model_id,
        tool_evidence,
        explainer_chain=explanation_chain,
    )
    summary = (
        diagnosis.explanation
        if diagnosis.explanation is not None
        else f"Rule diagnosis: {diagnosis.cause} ({'; '.join(diagnosis.evidence)})"
    )
    logger.info(
        "Rule diagnosis complete (incident=%s, cause=%s, action=%s, explanation_status=%s)",
        incident_id,
        diagnosis.cause,
        diagnosis.action,
        diagnosis.explanation_status,
    )
    return {
        "model_id": model_id,
        "incident_type": diagnosis.cause,
        "root_cause": summary,
        "remediation_plan": diagnosis.action,
        "evidence": diagnosis.evidence,
        "explanation": diagnosis.explanation,
        "explanation_status": diagnosis.explanation_status,
        "decision_source": "rules",
        "tool_evidence": tool_evidence,
        "current_status": "diagnosis_complete",
    }


def remediation_agent(state: IncidentState) -> IncidentState:
    incident_id = state.get("incident_id")
    model_id = _model_id(state)
    model_config = model_registry.get(model_id)
    cause = state.get("incident_type") or "unknown"
    requested_action = state.get("remediation_plan") or "manual"

    if cause not in RETRAINABLE_CAUSES or requested_action != "retrain_candidate":
        action_name = "manual"
    else:
        enforced = enforce_diagnosis_policy(
            DiagnosisResult(
                evidence=list(state.get("evidence") or ["rule decision"]),
                cause=cause,
                action="retrain_candidate",
                confidence=1.0,
            ),
            model_id,
            model_config.allowed_actions,
        )
        action_name = enforced.action

    logger.info(
        "Rule remediation execution (incident=%s, cause=%s, action=%s)",
        incident_id,
        cause,
        action_name,
    )
    if action_name == "retrain_candidate" and cause in RETRAINABLE_CAUSES:
        execution = execute_allowlisted_action(
            action_name,
            incident_id,
            model_config,
            LORA_SCRIPT,
        )
        if execution.stdout:
            logger.info("Remediation stdout (incident=%s): %s", incident_id, execution.stdout)
        if execution.stderr:
            logger.error("Remediation stderr (incident=%s): %s", incident_id, execution.stderr)
        status = execution.status
    else:
        status = "manual_action_required"
    return {
        "model_id": model_id,
        "remediation_plan": action_name,
        "decision_source": "rules",
        "current_status": status,
    }


def create_mlops_graph(checkpoint_database: Path = CHECKPOINT_DATABASE):
    checkpoint_database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(checkpoint_database, check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()

    builder = StateGraph(IncidentState)
    builder.add_node("monitoring", monitoring_agent)
    builder.add_node("root_cause", root_cause_analyst)
    builder.add_node("remediation", remediation_agent)
    builder.add_edge(START, "monitoring")
    builder.add_edge("monitoring", "root_cause")
    builder.add_edge("root_cause", "remediation")
    builder.add_edge("remediation", END)
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["remediation"],
    )


mlops_graph = create_mlops_graph()
