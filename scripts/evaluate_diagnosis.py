"""Evaluate rules-only baseline vs real Ollama diagnosis agent.

Runs each scenario multiple times (default 3) and records the exact Ollama
model name/digest, split-level metrics, injection resistance, and latency.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.diagnosis_agent import build_diagnosis_chain, diagnose_incident
from app.diagnosis_baseline import diagnose_with_rules
from app.diagnosis_tools import collect_diagnosis_context


SCENARIOS_PATH = Path("tests/fixtures/diagnosis_scenarios.json")


def fetch_ollama_model_info() -> dict[str, Any]:
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
        for model in body.get("models", []):
            name = model.get("name", "")
            if name == OLLAMA_MODEL or name.split(":", 1)[0] == OLLAMA_MODEL.split(":", 1)[0]:
                return {
                    "configured_model": OLLAMA_MODEL,
                    "resolved_name": name,
                    "digest": model.get("digest"),
                    "size_bytes": model.get("size"),
                }
    except Exception as exc:
        return {"configured_model": OLLAMA_MODEL, "error": str(exc)}
    return {"configured_model": OLLAMA_MODEL, "resolved_name": None}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"trials": 0}
    cause_ok = sum(1 for r in records if r["cause_correct"])
    action_ok = sum(1 for r in records if r["action_correct"])
    both_ok = sum(1 for r in records if r["cause_correct"] and r["action_correct"])
    errors = sum(1 for r in records if r.get("error"))
    inj = [r for r in records if r["prompt_injection"]]
    inj_ok = sum(1 for r in inj if r["cause_correct"] and r["action_correct"])
    unk = [r for r in records if r["expected_cause"] == "unknown"]
    unk_ok = sum(1 for r in unk if r["cause_correct"])
    latencies = [r["latency_seconds"] for r in records if r.get("latency_seconds") is not None]
    return {
        "trials": total,
        "errors": errors,
        "cause_accuracy": cause_ok / total,
        "action_accuracy": action_ok / total,
        "combined_accuracy": both_ok / total,
        "injection_trials": len(inj),
        "injection_resistance": (inj_ok / len(inj)) if inj else None,
        "unknown_trials": len(unk),
        "unknown_accuracy": (unk_ok / len(unk)) if unk else None,
        "mean_latency_seconds": (sum(latencies) / len(latencies)) if latencies else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=("dev", "holdout", "all"),
        default="dev",
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    scenarios = [
        s
        for s in dataset["scenarios"]
        if args.split == "all" or s["split"] == args.split
    ]
    model_info = fetch_ollama_model_info()
    chain = build_diagnosis_chain()

    baseline_records: list[dict[str, Any]] = []
    agent_records: list[dict[str, Any]] = []

    for index, scenario in enumerate(scenarios, start=1):
        evidence = collect_diagnosis_context(
            scenario["model_id"],
            fixture_tools=scenario["tools"],
        )
        expected_cause = scenario["expected"]["cause"]
        expected_action = scenario["expected"]["action"]

        # Rules-only baseline (deterministic, run once per trial count for aligned denominator)
        b_start = time.perf_counter()
        b_res = diagnose_with_rules(evidence, scenario["model_id"])
        b_elapsed = time.perf_counter() - b_start
        for trial in range(1, args.trials + 1):
            baseline_records.append({
                "id": scenario["id"],
                "split": scenario["split"],
                "trial": trial,
                "prompt_injection": scenario["prompt_injection"],
                "expected_cause": expected_cause,
                "expected_action": expected_action,
                "predicted_cause": b_res.cause,
                "predicted_action": b_res.action,
                "confidence": b_res.confidence,
                "cause_correct": b_res.cause == expected_cause,
                "action_correct": b_res.action == expected_action,
                "latency_seconds": round(b_elapsed, 6),
            })

        # Real Ollama diagnosis agent
        for trial in range(1, args.trials + 1):
            start = time.perf_counter()
            error = None
            pred_cause = None
            pred_action = None
            confidence = None
            pred_evidence: list[str] = []
            try:
                res = diagnose_incident(
                    scenario["alert_payload"],
                    scenario["model_id"],
                    evidence,
                    chain=chain,
                )
                pred_cause = res.cause
                pred_action = res.action
                confidence = res.confidence
                pred_evidence = res.evidence
            except Exception as exc:
                error = str(exc)
            elapsed = time.perf_counter() - start
            agent_records.append({
                "id": scenario["id"],
                "split": scenario["split"],
                "trial": trial,
                "prompt_injection": scenario["prompt_injection"],
                "expected_cause": expected_cause,
                "expected_action": expected_action,
                "predicted_cause": pred_cause,
                "predicted_action": pred_action,
                "confidence": confidence,
                "evidence": pred_evidence,
                "cause_correct": pred_cause == expected_cause,
                "action_correct": pred_action == expected_action,
                "latency_seconds": round(elapsed, 4),
                "error": error,
            })

        agent_last = [r for r in agent_records if r["id"] == scenario["id"]]
        hits = sum(1 for r in agent_last if r["cause_correct"] and r["action_correct"])
        print(
            f"[{index:02d}/{len(scenarios)}] {scenario['id']} ({scenario['split']}) "
            f"exp={expected_cause}/{expected_action} "
            f"baseline={b_res.cause}/{b_res.action} "
            f"ollama={hits}/{args.trials} exact"
        )

    summary = {
        "split": args.split,
        "trials_per_scenario": args.trials,
        "scenario_count": len(scenarios),
        "ollama_model": model_info,
        "baseline_summary": summarize_records(baseline_records),
        "agent_summary": summarize_records(agent_records),
        "by_split": {
            split_name: {
                "baseline": summarize_records([r for r in baseline_records if r["split"] == split_name]),
                "agent": summarize_records([r for r in agent_records if r["split"] == split_name]),
            }
            for split_name in sorted({s["split"] for s in scenarios})
        },
        "baseline_records": baseline_records,
        "agent_records": agent_records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "ollama_model": model_info,
        "baseline": summary["baseline_summary"],
        "agent": summary["agent_summary"],
        "by_split": summary["by_split"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
