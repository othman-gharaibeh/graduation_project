import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import (
    BASE_MODEL_PATH,
    CHECKPOINT_DATABASE,
    LORA_SCRIPT,
    MODEL_DIRECTORY,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)
from app.model_metadata import build_model_context
from app.remediation import execute_allowlisted_command


logger = logging.getLogger(__name__)


class IncidentState(TypedDict):
    incident_id: str
    alert_payload: Dict[str, Any]
    incident_type: Optional[str]
    severity: str
    root_cause: Optional[str]
    remediation_plan: Optional[str]
    deployment_approved: bool
    current_status: str


class MonitoringExtraction(BaseModel):
    incident_type: str = Field(description="The core issue, e.g., 'data_drift', 'latency_spike'")
    severity: str = Field(description="The severity level: 'critical', 'warning', or 'info'")


class RootCauseExtraction(BaseModel):
    root_cause_summary: str
    recommended_action: str


class RemediationPlan(BaseModel):
    action_name: str
    execution_command: str


llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    verbose=True,
)

monitoring_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are an expert SRE / MLOps Monitoring Agent. Parse the Prometheus payload and extract the incident type and severity."),
        ("human", "Alert Payload:\n{payload}"),
    ])
    | llm.with_structured_output(MonitoringExtraction)
)

rca_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are an expert ML model root-cause analyst. Base conclusions only on the alert payload and saved-model metadata. Describe evidence gaps, and never claim weights caused an issue without evidence."),
        ("human", "Incident Type: {incident_type}\n\nAlert Payload:\n{alert_payload}\n\nSaved Model Metadata:\n{model_metadata}"),
    ])
    | llm.with_structured_output(RootCauseExtraction)
)

remediation_chain = (
    ChatPromptTemplate.from_messages([
        ("system", f"You are an expert MLOps Remediation Agent. For drift, use exactly: python lora_finetune.py --model {BASE_MODEL_PATH.name} --incident <incident_id>. For routing mismatch, provide a manual action only; the service will not execute routing restarts."),
        ("human", "Incident: {incident_type}\nIncident ID: {incident_id}\nRoot Cause: {root_cause}\nRecommendation: {recommended_action}"),
    ])
    | llm.with_structured_output(RemediationPlan)
)


def monitoring_agent(state: IncidentState) -> IncidentState:
    incident_id = state.get("incident_id")
    logger.info("Ollama request: monitoring analysis (incident=%s)", incident_id)
    result = monitoring_chain.invoke({
        "payload": json.dumps(state.get("alert_payload", {}), indent=2)
    })
    logger.info(
        "Ollama response: monitoring analysis (incident=%s, type=%s, severity=%s)",
        incident_id,
        result.incident_type,
        result.severity,
    )
    return {
        "incident_type": result.incident_type,
        "severity": result.severity,
        "current_status": "analyzing",
    }


def root_cause_analyst(state: IncidentState) -> IncidentState:
    alert_payload = state.get("alert_payload", {})
    incident_id = state.get("incident_id")
    logger.info("Ollama request: root-cause analysis (incident=%s)", incident_id)
    result = rca_chain.invoke({
        "incident_type": state.get("incident_type") or "unknown",
        "alert_payload": json.dumps(alert_payload, indent=2),
        "model_metadata": build_model_context(alert_payload, MODEL_DIRECTORY),
    })
    logger.info(
        "Ollama response: root-cause analysis (incident=%s, summary=%s, recommendation=%s)",
        incident_id,
        result.root_cause_summary,
        result.recommended_action,
    )
    return {
        "root_cause": result.root_cause_summary,
        "remediation_plan": result.recommended_action,
        "current_status": "diagnosis_complete",
    }


def remediation_agent(state: IncidentState) -> IncidentState:
    incident_id = state.get("incident_id")
    logger.info("Ollama request: remediation plan (incident=%s)", incident_id)
    result = remediation_chain.invoke({
        "incident_type": state.get("incident_type"),
        "incident_id": state.get("incident_id"),
        "root_cause": state.get("root_cause"),
        "recommended_action": state.get("remediation_plan"),
    })
    logger.info(
        "Ollama response: remediation plan (incident=%s, action=%s, command=%s)",
        incident_id,
        result.action_name,
        result.execution_command,
    )
    if state.get("incident_type") == "data_drift":
        execution = execute_allowlisted_command(result.execution_command, LORA_SCRIPT)
        if execution.stdout:
            print(execution.stdout)
        if execution.stderr:
            print(execution.stderr)
        status = execution.status
    else:
        status = "manual_action_required"
    return {
        "remediation_plan": result.execution_command,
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

