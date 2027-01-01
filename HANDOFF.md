# Handoff

You are taking over this project from another coding agent. You have no memory of
that work, so this file and the Git history are your context. This file was
written from the old agent's reports. Where it disagrees with the code, trust the
code and tell me.

## Project
Human-approved incident response for image classification models, running on our
own servers. Stack: FastAPI, LangGraph, LangChain/Ollama, TensorFlow/Keras,
MLflow, SQLite, Streamlit. Use Python 3.11.9 (a run with 3.14 failed).

## Where the last agent stopped
Branch `stage-5` in `C:\Users\othma\Desktop\copy`. All Stage 5 security and
rules-first fixes are committed (`bc2ea86`). All 75 tests pass locally
(`Ran 75 tests in 29.702s`, `OK`). In a fresh clone (as CI runs), the forbidden-file
check passes, 70 tests pass, and **5 tests fail/error because
`models/fracture_model.keras.zip` is no longer tracked** (awaiting user decision
before changing them). Docker Compose could not be built/started because Docker,
Podman, and WSL are not installed on this host. Stopped for Stage 5 review.

## Before changing anything
1. Read `docs/stage2_detection_evaluation.md` and `docs/stage3_start.md`.
2. Check the current branch (expected: `stage-3`), `git status`, `git log` and
   `git diff 0349571`.
3. Run the tests.
4. Mark each Next item as done, half done or not started, and report any test
   failures. Wait for my OK.

## Done
- Stage 1: per-model config and adapters, `model_id`, and a Flowers model
  (EfficientNetB0, 5 classes). Verified in `app/model_config.py`,
  `app/model_adapters.py`, and `config/models/`.
- Stage 2 (approved): drift detection and alert grouping. Temperature calibration
  is off. Mild darkening is often missed.
- Stage 3 so far (commit `0349571`): labelling needs the approval API token;
  flagged images are stored for Flowers only and deleted after labelling; Flowers
  split is 2,562 training, 363 validation and 741 frozen test, with a manifest;
  one fresh head was trained (93.11% validation accuracy, no test score reported).
- Stage 3 hardening completed:
  - Fracture retraining and promotion disabled (`allowed_actions: []`,
    `retraining_method: manual`, `lora_finetune.py` exits with disabled message);
    drift incidents go to manual handling.
  - Fracture accuracy figures and drift false-alarm rates marked invalid /
    optimistic (289 exact hash overlaps) in `README.md`, `docs/architecture.md`,
    and `docs/stage2_detection_evaluation.md`; stale Flowers/fracture notes in
    `README.md` cleaned up.
  - Flowers feedback head retraining enabled (`retrain_candidate`,
    `keras_dense_head`, `scripts/train_flowers_feedback.py`) using labelled
    features plus frozen-manifest `training` features only (never `frozen_test`),
    with offline unit tests in `tests/test_feedback_training.py`.
  - Flowers promotion gate and rollback (`scripts/promote_flowers.py`,
    `scripts/rollback_flowers.py`) fixed (`beats_current` `NameError`) and
    covered by offline temp-MLflow tests in `tests/test_promotion.py` (accept
    better, reject worse, reject per-class recall drop, rollback to previous
    champion).
  - E2E demo (`scripts/e2e_demo.py`) and lifecycle test
    (`tests/test_e2e_lifecycle.py`) moved to Flowers.
  - Flowers LoRA (rank 8) vs plain head retraining comparison completed across
    3 seeds (6 runs) on `training` (2,562) and `validation` (363) splits only,
    without touching `frozen_test`, MLflow aliases, or the serving model.
    Mean validation accuracy: plain head 93.48% (2.394 s, 6,405 params) vs
    LoRA 93.20% (2.527 s, 10,285 params); diff −0.28 pp (< 2.00 pp rule), so
    **plain head retraining** is selected. See
    `docs/stage3_lora_vs_head_comparison.md`.
  - Flowers champion (`flower_efficientnetb0_clean_split.keras`) scored once
    on the frozen 741-image test set: 91.63% accuracy (`docs/stage3_champion_frozen_test.md`);
    nothing changed based on that score.
  - Explicit test added proving `modality_mismatch` never runs retraining even
    if the LLM proposes `retrain_candidate` (`tests/test_workflow_logging.py`).
- Stage 4 (on branch `stage-4`):
  - 40 scenarios (28 dev, 12 holdout; 8 prompt-injection; 7 `unknown`) committed
    before evaluation (`55bd582`).
  - Read-only tools (`app/diagnosis_tools.py`), structured diagnosis agent with
    `<untrusted_alert_data>` isolation and server-side policy enforcement
    (`app/diagnosis_agent.py`), rules-only baseline
    (`app/diagnosis_baseline.py`), evaluator (`scripts/evaluate_diagnosis.py`),
    and offline unit tests (`tests/test_diagnosis.py`).
  - Prompt tuned on `dev` only (v1→v4); locked v4 evaluated 3× on untouched
    `holdout` using `llama3.1:latest` (8.0B Q4_K_M): 75.0% cause / 83.3%
    action / 66.7% combined / 66.7% injection resistance / 100.0% unknown /
    3.54 s latency vs rules baseline 100.0% / 0.02 ms. Zero policy violations
    across all 120 v4 trials. Report in `docs/evaluation.md`.
  - Pre-Stage-5 finalization (`0a43708`): untracked `mlflow.db` from Git and
    ignored `*.db` / images / models; updated `docs/evaluation.md` with
    holdout disclosures; added `diagnose_with_rules_and_explanation()` so rules
    decide cause and action, LLM only explains without raw alert text, and
    Ollama outages fall back cleanly to the rule decision.
- Stage 5 (on branch `stage-5`):
  - Alert deduplication by `(fingerprint, startsAt)` via SQLite unique partial
    index (`app/incidents.py`, `app/api.py`).
  - Separate `MLOPS_WEBHOOK_TOKEN` (`X-Webhook-Token`) enforced on
    `/webhook/alertmanager` when configured (`app/config.py`, `app/api.py`).
  - User accounts with stdlib `scrypt` salted password hashes (never plain
    passwords), SHA-256 hashed session tokens, `operator` / `viewer` RBAC,
    `POST /auth/login`, and approval audit log (`GET /audit/logs`) in
    `app/auth.py` and `app/api.py`.
  - `Dockerfile`, `.dockerignore`, `docker-compose.yml`, and
    `.github/workflows/ci.yml` excluding `.env`, databases, models, and images.
  - Offline tests in `tests/test_stage5.py`.
  - Stage 5 review fixes (`bc2ea86`):
    - `app/workflow.py` now uses rules-decide, LLM-explains (no raw alert text
      sent to LLM; falls back cleanly when Ollama is down). End-to-end tests in
      `tests/test_e2e_lifecycle.py` and `tests/test_workflow_logging.py`.
    - Untracked 4 legacy model binaries (`git rm --cached`, kept locally);
      documented how to obtain models in `README.md`.
    - `POST /webhook/alertmanager` now returns `503` when `MLOPS_WEBHOOK_TOKEN`
      is unset and accepts `Authorization: Bearer` (Alertmanager format) or
      `X-Webhook-Token`.
    - Shared `X-API-Token` downgraded to read-only `viewer` (`403` on approve,
      reject, and label); added `scripts/create_user.py` and documented first
      operator bootstrap in `README.md`.
- Local test run (`.venv\Scripts\python.exe`, Python 3.11.9): 75 passed (`OK`).
- Fresh-clone test run (no untracked models): forbidden-file check passes;
  70 passed, 3 failed (`tests/test_api.py` 503 check before mocked predictor),
  2 errored (`tests/test_training.py` loading real `fracture_model.keras.zip`).
  Also noted: 2,317 legacy images under `models/test/` are still tracked in Git.
- Docker Compose build/start blocked: Docker, Podman, and WSL are not installed.
- The live Streamlit and Ollama workflow has not been verified.

## Next: Stage 5 review
1. Decide how to handle the 5 tests that need `models/fracture_model.keras.zip`
   in CI (mock path check in `test_api.py` and skip/guard real-model tests in
   `test_training.py`) and whether to untrack the 2,317 `models/test/` images.
2. Run Docker Compose build/start on a host with Docker installed.
3. Wait for final approval of Stage 5.

## Later, one stage at a time
**Stage 4:** give the diagnosis agent read-only tools (prediction stats, model
history, reference comparison, past incidents). It returns cause, evidence, an
allowlisted action and confidence; "unknown" is allowed. Treat alert text as
untrusted. Create 30-50 scenarios with known causes, compare a rules-only
baseline with the real Ollama agent, and write results to `docs/evaluation.md`.

**Stage 5:** deduplicate alerts by fingerprint and `startsAt`; add user accounts,
operator and viewer roles and an approval audit log; use a separate webhook
token; add Docker Compose and CI.

**Out of scope:** Kubernetes, Kafka, multi-tenancy, actions without approval,
object detection, text models.

## Rules
- Keep human approval before actions, allowlisted server-configured commands
  only, no shell commands built from LLM output, manual model promotion and no
  image storage by default.
- Never train, tune or calibrate on the frozen test set.
- Never print or commit secrets. Keep images, datasets and models out of Git.
- Never invent results.
- Tests stay offline, with a mocked LLM and no training.
- Ask before any training run, download, major dependency, breaking API change or
  data deletion.
- Commit after each item and update the Done and Next lists in this file.
- Stop for my review at the end of each stage.
