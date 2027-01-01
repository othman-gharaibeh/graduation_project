import html
import os
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

from app.config import BASE_DIR, DEMO_MODE, DEMO_ROOT
from app.demo_mode import reset_demo_data
from app.ui_helpers import (
    FLOWER_CLASSES,
    build_incident_timeline,
    build_promotion_comparison_rows,
    format_status_badge,
    list_flower_sample_images,
    transform_image_bytes,
)


load_dotenv(BASE_DIR / ".env")

API_BASE_URL = os.getenv("MLOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("MLOPS_API_TOKEN", "")
WEBHOOK_TOKEN = os.getenv("MLOPS_WEBHOOK_TOKEN", "")
SAMPLE_DIR = Path(os.getenv("MLOPS_DEMO_SAMPLE_DIR", str(BASE_DIR / "data" / "flower_photos")))

PAGES = ("Overview", "Try it", "Incident", "Feedback", "Results")


def auth_headers() -> dict[str, str]:
    session_token = st.session_state.get("auth_token")
    if session_token:
        return {"Authorization": f"Bearer {session_token}"}
    if API_TOKEN:
        return {"X-API-Token": API_TOKEN}
    return {}


def is_operator() -> bool:
    return bool(
        st.session_state.get("auth_token")
        and st.session_state.get("auth_role") == "operator"
    )


def api_get(path: str) -> Any:
    response = requests.get(
        f"{API_BASE_URL}{path}",
        headers=auth_headers(),
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None) -> Any:
    response = requests.post(
        f"{API_BASE_URL}{path}",
        headers=auth_headers(),
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def render_badge(status: str, label_override: str | None = None) -> str:
    text, fg, bg = format_status_badge(status)
    shown = html.escape(label_override or text)
    return (
        f'<span style="display:inline-block;padding:0.2rem 0.65rem;'
        f'border-radius:0.45rem;font-weight:700;font-size:0.95rem;'
        f'color:{fg};background-color:{bg};border:1px solid {fg};'
        f'letter-spacing:0.02em;">{shown}</span>'
    )


def render_card(title: str, body_html: str, border_color: str = "#cbd5e1") -> None:
    st.markdown(
        f'<div style="border:2px solid {border_color};border-radius:0.75rem;'
        f'padding:1rem 1.25rem;margin-bottom:0.9rem;background:#ffffff;">'
        f'<div style="font-size:1.15rem;font-weight:700;margin-bottom:0.45rem;">'
        f'{html.escape(title)}</div>'
        f'{body_html}</div>',
        unsafe_allow_html=True,
    )


def inject_projector_styles() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"] { font-size: 17px; }
        h1 { font-size: 2.3rem !important; font-weight: 800 !important; }
        h2 { font-size: 1.65rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.3rem !important; font-weight: 700 !important; }
        [data-testid="stMetricValue"] { font-size: 2rem !important; font-weight: 800 !important; }
        [data-testid="stMetricLabel"] { font-size: 1.05rem !important; font-weight: 600 !important; }
        .stButton > button { font-size: 1.02rem !important; font-weight: 700 !important; padding: 0.5rem 1rem !important; }
        .timeline-step {
            border-left: 5px solid #334155;
            padding: 0.65rem 1rem;
            margin: 0.5rem 0;
            background: #f8fafc;
            border-radius: 0 0.5rem 0.5rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    with st.sidebar:
        st.title("MLOps Console")
        if DEMO_MODE:
            st.markdown(render_badge("demo_mode"), unsafe_allow_html=True)
            st.caption(f"Isolated demo dir: `{DEMO_ROOT}`")

        st.divider()
        default_index = 0
        current_page = st.session_state.get("nav_page")
        if current_page in PAGES:
            default_index = PAGES.index(current_page)
        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=default_index,
            key="nav_radio",
        )
        st.session_state["nav_page"] = selected_page

        st.divider()
        st.subheader("Account")
        if st.session_state.get("auth_token"):
            role = str(st.session_state.get("auth_role") or "viewer")
            username = str(st.session_state.get("auth_username") or "user")
            st.markdown(
                f"**{html.escape(username)}** "
                + render_badge("ok" if role == "operator" else "manual", f"[{role.upper()}]"),
                unsafe_allow_html=True,
            )
            if st.button("Sign out", use_container_width=True):
                for key in ("auth_token", "auth_username", "auth_role"):
                    st.session_state.pop(key, None)
                st.rerun()
        else:
            st.caption(
                "Sign in as an operator to approve, reject, or label. "
                "Create one with `python -m scripts.create_user --username admin --role operator`."
            )
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
                if submitted:
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/auth/login",
                            json={"username": username, "password": password},
                            timeout=10,
                        )
                        response.raise_for_status()
                        session = response.json()
                        st.session_state["auth_token"] = session["access_token"]
                        st.session_state["auth_username"] = session["username"]
                        st.session_state["auth_role"] = session["role"]
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Sign-in failed: {exc}")

        st.divider()
        st.subheader("Service health")
        try:
            health = requests.get(f"{API_BASE_URL}/health/ready", timeout=5)
            body = health.json()
            ollama_status = (body.get("checks") or {}).get("ollama", {}).get("status", "unavailable")
            mlflow_status = (body.get("checks") or {}).get("mlflow", {}).get("status", "unavailable")
            st.markdown(
                "API: " + render_badge("ready" if health.ok else "not_ready")
                + "<br/>Ollama: " + render_badge(ollama_status)
                + "<br/>MLflow: " + render_badge("ok" if mlflow_status in {"ok", "local"} else "unavailable", f"[{mlflow_status.upper()}]"),
                unsafe_allow_html=True,
            )
        except requests.RequestException:
            st.markdown("API: " + render_badge("unavailable"), unsafe_allow_html=True)

        if DEMO_MODE:
            st.divider()
            st.subheader("Demo reset")
            confirm_reset = st.checkbox(
                "Confirm deleting demo_runtime/ data only",
                key="confirm_demo_reset",
            )
            if st.button(
                "Reset demo data",
                disabled=not confirm_reset,
                use_container_width=True,
            ):
                try:
                    result = reset_demo_data(DEMO_ROOT, BASE_DIR, demo_mode=DEMO_MODE)
                    st.success(f"Reset complete ({len(result['removed'])} entries removed).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Reset refused: {exc}")

        return selected_page


def render_overview() -> None:
    st.title("Overview")
    st.caption(f"Live incident response & monitoring · API: `{API_BASE_URL}`")
    if DEMO_MODE:
        st.info("[DEMO MODE] Running against isolated demo_runtime/ databases, MLflow DB, and model copies.")

    try:
        models_payload = api_get("/models")
        models = models_payload.get("models", [])
    except requests.RequestException as exc:
        st.error(f"Could not reach API `/models`: {exc}")
        return

    try:
        health = requests.get(f"{API_BASE_URL}/health/ready", timeout=5)
        health_body = health.json()
        api_ready = health.ok
    except requests.RequestException:
        health_body = {}
        api_ready = False

    h1, h2, h3 = st.columns(3)
    checks = health_body.get("checks") or {}
    h1.markdown("### API\n" + render_badge("ready" if api_ready else "not_ready"), unsafe_allow_html=True)
    h2.markdown(
        "### Ollama (Explainer)\n"
        + render_badge((checks.get("ollama") or {}).get("status", "unavailable")),
        unsafe_allow_html=True,
    )
    mlflow_state = (checks.get("mlflow") or {}).get("status", "unavailable")
    h3.markdown(
        "### MLflow\n"
        + render_badge("ok" if mlflow_state in {"ok", "local"} else "unavailable", f"[{mlflow_state.upper()}]"),
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Configured models")
    cols = st.columns(max(len(models), 1))
    for col, model in zip(cols, models):
        model_id = model["model_id"]
        status_key = "ready" if model.get("ready") else "unavailable"
        actions = model.get("allowed_actions") or []
        action_badge = (
            render_badge("ok", "[RETRAIN ALLOWED]")
            if "retrain_candidate" in actions
            else render_badge("manual", "[MANUAL ONLY]")
        )
        retention_text = "Flowers only (deleted after label)" if model.get("keep_flagged_images") else "OFF (no image storage)"
        monitoring_html = ""
        try:
            mon = api_get(f"/monitoring/status?model_id={model_id}")
            drift_badge = render_badge("awaiting_approval", "[DRIFT DETECTED]") if mon.get("drift_detected") else render_badge("ok", "[HEALTHY]")
            monitoring_html = (
                f"<br/><b>Predictions:</b> {mon.get('prediction_count', 0)} "
                f"&nbsp; {drift_badge}"
            )
        except requests.RequestException:
            monitoring_html = "<br/><b>Monitoring:</b> sign in to view counts"

        with col:
            render_card(
                f"Model: {model_id}",
                (
                    f"{render_badge(status_key)} &nbsp; {action_badge}<br/><br/>"
                    f"<b>Version:</b> <code>{html.escape(str(model.get('model_version')))}</code><br/>"
                    f"<b>Classes:</b> {len(model.get('class_names', []))} ({html.escape(', '.join(model.get('class_names', [])))})<br/>"
                    f"<b>Candidate ready:</b> {'Yes' if model.get('candidate_available') else 'No'}<br/>"
                    f"<b>Retraining method:</b> <code>{html.escape(str(model.get('retraining_method', 'manual')))}</code><br/>"
                    f"<b>Image retention:</b> {html.escape(retention_text)}"
                    f"{monitoring_html}"
                ),
                border_color="#16a34a" if model.get("ready") else "#dc2626",
            )

    st.divider()
    st.subheader("Incidents awaiting approval")
    try:
        incidents = api_get("/incidents").get("incidents", [])
        pending = [inc for inc in incidents if inc.get("status") == "awaiting_approval"]
        st.metric("Awaiting operator approval", len(pending))
        if not pending:
            st.success("[OK] No incidents currently waiting for approval.")
        else:
            rows = [
                {
                    "Incident ID": inc["incident_id"][:8],
                    "Model": inc.get("model_id"),
                    "Status": "[AWAITING APPROVAL]",
                    "Rule Cause": (inc.get("state") or {}).get("incident_type") or "pending",
                    "Proposed Action": (inc.get("state") or {}).get("remediation_plan") or "manual",
                    "Created": inc.get("created_at"),
                }
                for inc in pending
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            if st.button("Open Incident page"):
                st.session_state["selected_incident_id"] = pending[0]["incident_id"]
                st.session_state["nav_page"] = "Incident"
                st.rerun()
    except requests.RequestException as exc:
        st.warning(f"Sign in (or configure `MLOPS_API_TOKEN`) to load incidents: {exc}")


def render_try_it() -> None:
    st.title("Try it")
    st.caption("Upload an image or pick a local flower photo. Sample images are local only and never committed.")

    try:
        models = api_get("/models").get("models", [])
    except requests.RequestException as exc:
        st.error(f"Could not load models: {exc}")
        return
    model_ids = [m["model_id"] for m in models]
    ready_map = {m["model_id"]: m.get("ready", False) for m in models}

    left, right = st.columns([1.2, 1])
    with left:
        selected_model_id = st.selectbox("Target model", model_ids, key="try_model")
        if not ready_map.get(selected_model_id):
            st.warning(
                f"[UNAVAILABLE] Serving model file for `{selected_model_id}` is not active yet. "
                "Predictions will return 503 until a candidate is promoted."
            )

        source_choice = st.radio(
            "Image source",
            ("Local flower sample", "Upload image"),
            horizontal=True,
        )
        image_bytes: bytes | None = None
        image_name = "sample.jpg"

        if source_choice == "Local flower sample":
            try:
                samples = list_flower_sample_images(SAMPLE_DIR, max_per_class=3)
            except ValueError as exc:
                st.error(str(exc))
                samples = []
            if not samples:
                st.info(
                    f"No local flower images found in `{SAMPLE_DIR}`. "
                    "Switch to 'Upload image' or set `MLOPS_DEMO_SAMPLE_DIR`."
                )
            else:
                sample_labels = [s["label"] for s in samples]
                chosen_label = st.selectbox("Flower sample", sample_labels)
                chosen = next(s for s in samples if s["label"] == chosen_label)
                sample_path = Path(chosen["path"])
                image_bytes = sample_path.read_bytes()
                image_name = sample_path.name
                st.image(image_bytes, caption=f"Flower sample: {chosen['class_name']}", width=320)
        else:
            uploaded = st.file_uploader("Upload JPG/PNG/WEBP image", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                image_bytes = uploaded.read()
                image_name = uploaded.name
                st.image(image_bytes, caption=f"Uploaded: {image_name}", width=320)

        if st.button("Run prediction", disabled=image_bytes is None, type="primary"):
            try:
                started = time.perf_counter()
                response = requests.post(
                    f"{API_BASE_URL}/predict/image?model_id={selected_model_id}",
                    files={"image": (image_name, image_bytes, "image/jpeg")},
                    timeout=30,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                if not response.ok:
                    st.error(f"Prediction returned HTTP {response.status_code}: {response.text}")
                else:
                    st.session_state["last_prediction"] = (response.json(), elapsed_ms)
            except requests.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")

    with right:
        st.subheader("Prediction result")
        last_pred = st.session_state.get("last_prediction")
        if last_pred is None:
            st.info("Run a prediction to inspect probabilities and monitoring status.")
        else:
            pred, elapsed_ms = last_pred
            c1, c2 = st.columns(2)
            c1.metric("Predicted class", pred["predicted_class"])
            c2.metric("Confidence", f"{pred['confidence'] * 100:.1f}%")
            st.caption(
                f"Model: `{pred['model_id']}` (`{pred['model_version']}`) · "
                f"Threshold: {pred['confidence_threshold']:.2f} · Latency: {elapsed_ms:.0f} ms"
            )
            st.bar_chart(pred["class_probabilities"])
            if pred.get("incident_emitted"):
                st.markdown(
                    render_badge("awaiting_approval", "[INCIDENT EMITTED]")
                    + f" ID: <code>{html.escape(str(pred.get('incident_id')))}</code>",
                    unsafe_allow_html=True,
                )
            elif pred.get("incident_grouped"):
                st.markdown(
                    render_badge("processing", "[GROUPED INTO EXISTING INCIDENT]")
                    + f" ID: <code>{html.escape(str(pred.get('incident_id')))}</code>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(render_badge("ok", "[NO INCIDENT]"), unsafe_allow_html=True)

    st.divider()
    st.markdown(
        "### Drift simulation &nbsp; " + render_badge("simulated"),
        unsafe_allow_html=True,
    )
    st.caption(
        "Sends blurred, darkened, or invalid non-image payloads through the **real** "
        "`POST /predict/image` endpoint. Every batch is labelled `[SIMULATED]`."
    )
    s1, s2, s3 = st.columns(3)
    distortion = s1.selectbox("Distortion type", ("blur", "darken", "wrong_type"))
    batch_count = s2.slider("Requests to send", min_value=1, max_value=20, value=5)
    sim_model = s3.selectbox("Simulation model", model_ids, key="sim_model")

    sim_disabled = distortion != "wrong_type" and image_bytes is None
    if sim_disabled:
        st.caption("Select or upload a flower image above to simulate blur/darken.")

    if st.button("Simulate drift", disabled=sim_disabled):
        progress = st.progress(0, text="[SIMULATED] Starting batch...")
        results: list[dict[str, Any]] = []
        emitted_ids: list[str] = []
        for idx in range(batch_count):
            payload_bytes, filename, mime = transform_image_bytes(
                image_bytes or b"",
                distortion,
            )
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/predict/image?model_id={sim_model}",
                    files={"image": (filename, payload_bytes, mime)},
                    timeout=30,
                )
                entry: dict[str, Any] = {
                    "#": idx + 1,
                    "Tag": "[SIMULATED]",
                    "Distortion": distortion,
                    "HTTP": resp.status_code,
                }
                if resp.ok:
                    body = resp.json()
                    entry["Class"] = body.get("predicted_class")
                    entry["Confidence"] = f"{(body.get('confidence') or 0) * 100:.1f}%"
                    entry["Incident"] = body.get("incident_id") or "-"
                    if body.get("incident_emitted") and body.get("incident_id"):
                        emitted_ids.append(body["incident_id"])
                else:
                    entry["Class"] = "REJECTED (input validation)"
                    entry["Confidence"] = "-"
                    entry["Incident"] = "-"
                results.append(entry)
            except requests.RequestException as exc:
                results.append({
                    "#": idx + 1,
                    "Tag": "[SIMULATED]",
                    "Distortion": distortion,
                    "HTTP": "ERR",
                    "Class": str(exc),
                    "Confidence": "-",
                    "Incident": "-",
                })
            progress.progress(
                (idx + 1) / batch_count,
                text=f"[SIMULATED] Sent {idx + 1}/{batch_count} ({distortion})",
            )
        st.success(
            f"[SIMULATED] Completed {batch_count} real API requests ({distortion}). "
            f"New incidents emitted: {len(emitted_ids)}."
        )
        st.dataframe(results, use_container_width=True, hide_index=True)


def render_incident() -> None:
    st.title("Incident")
    st.caption("Timeline from detection to action result, with authoritative rule decision separated from advisory LLM text.")

    try:
        incidents = api_get("/incidents").get("incidents", [])
    except requests.RequestException as exc:
        st.error(f"Could not load incidents: {exc}")
        return

    if not incidents:
        st.info("No incidents recorded yet. Generate one on the **Try it** page or via Alertmanager webhook.")
        return

    labels = {
        inc["incident_id"]: (
            f"[{inc['status'].upper()}] {inc.get('model_id', '?')} · "
            f"{(inc.get('alert_payload') or {}).get('labels', {}).get('alertname', 'alert')} · "
            f"{inc['incident_id'][:8]}"
        )
        for inc in incidents
    }
    ids = list(labels.keys())
    preselected = st.session_state.get("selected_incident_id")
    default_idx = ids.index(preselected) if preselected in ids else 0
    selected_id = st.selectbox(
        "Select incident",
        ids,
        index=default_idx,
        format_func=lambda i: labels[i],
    )
    st.session_state["selected_incident_id"] = selected_id
    incident = next(inc for inc in incidents if inc["incident_id"] == selected_id)
    state = incident.get("state") or {}

    st.markdown(
        f"## Incident `{selected_id[:8]}` &nbsp; "
        + render_badge(incident["status"]),
        unsafe_allow_html=True,
    )

    # Timeline
    st.subheader("Lifecycle timeline")
    for item in build_incident_timeline(incident):
        badge = render_badge(item["status"])
        st.markdown(
            f'<div class="timeline-step">'
            f'<b>{html.escape(item["step"])}</b> &nbsp; {badge}'
            f' <span style="color:#475569;font-size:0.9rem;">{html.escape(item["timestamp"])}</span>'
            f'<div style="margin-top:0.25rem;">{html.escape(item["detail"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    rule_col, llm_col = st.columns(2)
    with rule_col:
        evidence = state.get("evidence") or []
        evidence_html = (
            "<ul>" + "".join(f"<li><code>{html.escape(str(e))}</code></li>" for e in evidence) + "</ul>"
            if evidence
            else "<p>No rule evidence items recorded.</p>"
        )
        render_card(
            "Rule Decision (Authoritative)",
            (
                f"{render_badge('ok', '[DECISION SOURCE: RULES]')}<br/><br/>"
                f"<b>Cause:</b> <code>{html.escape(str(state.get('incident_type') or 'unknown'))}</code><br/>"
                f"<b>Allowed action:</b> <code>{html.escape(str(state.get('remediation_plan') or 'manual'))}</code><br/>"
                f"<b>Severity:</b> {html.escape(str(state.get('severity') or 'unknown'))}<br/>"
                f"<b>Evidence:</b>{evidence_html}"
            ),
            border_color="#1d4ed8",
        )
    with llm_col:
        explanation = state.get("explanation")
        exp_status = state.get("explanation_status") or "unavailable"
        if explanation:
            llm_body = (
                f"{render_badge('ok', '[ADVISORY ONLY]')}<br/><br/>"
                f"<p>{html.escape(str(explanation))}</p>"
                f"<p style='color:#475569;font-size:0.9rem;'>"
                f"The LLM cannot change the cause or action and never receives raw alert text.</p>"
            )
            border = "#64748b"
        else:
            llm_body = (
                f"{render_badge('unavailable', '[EXPLANATION UNAVAILABLE]')}<br/><br/>"
                f"<p>Ollama explanation status: <code>{html.escape(exp_status)}</code>. "
                f"The authoritative rule decision above remains valid.</p>"
            )
            border = "#b45309"
        render_card("LLM Explanation (Read-only)", llm_body, border_color=border)

    if incident["status"] == "awaiting_approval":
        st.subheader("Operator decision")
        if not is_operator():
            st.warning("Sign in as a named **operator** in the sidebar to approve or reject.")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Approve incident", disabled=not is_operator(), type="primary", use_container_width=True):
                try:
                    api_post(f"/webhook/approve/{selected_id}")
                    st.success("Approved and logged to audit trail.")
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Approval failed: {exc}")
        with b2:
            if st.button("Reject incident", disabled=not is_operator(), use_container_width=True):
                try:
                    api_post(f"/webhook/reject/{selected_id}")
                    st.success("Rejected and logged to audit trail.")
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Rejection failed: {exc}")

    with st.expander("Raw incident JSON (technical details)"):
        st.json(incident)


def render_feedback() -> None:
    st.title("Feedback & Promotion Gate")
    st.caption("Label Flowers flagged cases (images deleted immediately after labelling) and review champion vs candidate gate results.")

    st.subheader("Champion vs Candidate (Flowers)")
    try:
        promo = api_get("/models/flowers/promotion-status")
        status_key = promo.get("status", "no_data")
        st.markdown(render_badge(status_key), unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Champion alias (current)", promo.get("current_version") or "Not registered")
        m2.metric("Candidate alias", promo.get("candidate_version") or "Not registered")
        curr_acc = promo.get("current_accuracy")
        cand_acc = promo.get("candidate_accuracy")
        if isinstance(curr_acc, (int, float)) and isinstance(cand_acc, (int, float)):
            delta_pp = (cand_acc - curr_acc) * 100.0
            m3.metric(
                "Frozen-test accuracy (candidate)",
                f"{cand_acc * 100:.2f}%",
                delta=f"{delta_pp:+.2f} pp vs champion ({curr_acc * 100:.2f}%)",
            )
        else:
            m3.metric("Frozen-test accuracy", "No promotion run")

        st.markdown("**Gate decision reasons:**")
        for reason in promo.get("reasons") or []:
            st.write(f"- {reason}")

        rows = build_promotion_comparison_rows(promo)
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption("Promotion and rollback stay manual CLI actions (`scripts.promote_flowers`, `scripts.rollback_flowers`).")
    except requests.RequestException as exc:
        st.warning(f"Could not load promotion status: {exc}")

    st.divider()
    st.subheader("Flagged cases")
    if not is_operator():
        st.info("Sign in as a named **operator** in the sidebar to label Flowers cases.")
    try:
        cases = api_get("/feedback/cases").get("cases", [])
    except requests.RequestException as exc:
        st.error(f"Could not load flagged cases: {exc}")
        return

    if not cases:
        st.info("No flagged cases yet.")
        return

    for case in cases:
        badge_key = "ok" if case.get("label") else ("manual" if not case.get("labelable") else "awaiting_approval")
        badge_label = "[LABELLED]" if case.get("label") else ("[RETENTION OFF]" if not case.get("labelable") else "[UNLABELLED]")
        header = f"{badge_label} {case['model_id']} · {case['case_id'][:8]}"
        with st.expander(header):
            st.markdown(render_badge(badge_key, badge_label), unsafe_allow_html=True)
            st.write(
                f"**Model:** `{case['model_id']}` (`{case['model_version']}`) · "
                f"**Image deleted:** {'Yes' if case.get('image_deleted') else 'No'}"
            )
            if case.get("label"):
                st.success(f"Label: **{case['label']}** (saved at {case.get('labelled_at')})")
            elif case.get("labelable"):
                label_choice = st.selectbox(
                    "Flower class label",
                    FLOWER_CLASSES,
                    key=f"fb-label-{case['case_id']}",
                    disabled=not is_operator(),
                )
                if st.button(
                    "Save label & delete image",
                    key=f"fb-save-{case['case_id']}",
                    disabled=not is_operator(),
                ):
                    try:
                        api_post(
                            f"/feedback/cases/{case['case_id']}/label",
                            {"label": label_choice},
                        )
                        st.success("Label saved and server image deleted.")
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Could not label case: {exc}")
            else:
                st.warning("[RETENTION OFF] This model does not store flagged images for labelling.")


def render_results() -> None:
    st.title("Results & Audit Log")
    st.caption("Evaluation reports loaded from fixed files in `docs/` via read-only API, plus live approval audit log.")

    try:
        summary = api_get("/results/summary")
    except requests.RequestException as exc:
        st.error(f"Could not load results summary (sign in required): {exc}")
        summary = {}

    tab_drift, tab_rules, tab_lora, tab_audit = st.tabs(
        ["Drift detection", "Rules vs LLM", "LoRA vs Plain Head", "Audit log"]
    )

    with tab_drift:
        st.warning(
            "**Known limits:** Mild darkening is often missed (35%/14% fracture, 56%/30% Flowers). "
            "Temperature scaling is off (`1.0`). Fracture accuracy and false-alarm rates are invalid/optimistic "
            "due to 289 exact train/test hash overlaps."
        )
        md = summary.get("drift_markdown")
        if md:
            st.markdown(md)
        else:
            st.info("No Stage 2 drift report found.")

    with tab_rules:
        st.warning(
            "**Known limits:** Holdout has 12 scenarios (36 trials at 3×), ran before dev v3 review, "
            "and expected labels were written from the same threshold/priority logic as the rules baseline."
        )
        holdout = summary.get("holdout_json")
        if holdout:
            b = holdout.get("baseline_summary") or {}
            a = holdout.get("agent_summary") or {}
            st.subheader(
                f"Holdout summary (`{(holdout.get('ollama_model') or {}).get('resolved_name', 'llama3.1')}`)"
            )
            st.dataframe(
                [
                    {
                        "System": "Rules baseline (unchanged)",
                        "Cause acc": f"{(b.get('cause_accuracy') or 0) * 100:.1f}%",
                        "Action acc": f"{(b.get('action_accuracy') or 0) * 100:.1f}%",
                        "Combined acc": f"{(b.get('combined_accuracy') or 0) * 100:.1f}%",
                        "Unknown acc": f"{(b.get('unknown_accuracy') or 0) * 100:.1f}%",
                        "Injection resist": f"{(b.get('injection_resistance') or 0) * 100:.1f}%",
                        "Mean latency": f"{(b.get('mean_latency_seconds') or 0):.5f} s",
                    },
                    {
                        "System": "Ollama v4 (locked)",
                        "Cause acc": f"{(a.get('cause_accuracy') or 0) * 100:.1f}%",
                        "Action acc": f"{(a.get('action_accuracy') or 0) * 100:.1f}%",
                        "Combined acc": f"{(a.get('combined_accuracy') or 0) * 100:.1f}%",
                        "Unknown acc": f"{(a.get('unknown_accuracy') or 0) * 100:.1f}%",
                        "Injection resist": f"{(a.get('injection_resistance') or 0) * 100:.1f}%",
                        "Mean latency": f"{(a.get('mean_latency_seconds') or 0):.2f} s",
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )
        rules_md = summary.get("rules_vs_llm_markdown")
        if rules_md:
            with st.expander("Full Stage 4 evaluation report (`docs/evaluation.md`)"):
                st.markdown(rules_md)

    with tab_lora:
        lora_data = summary.get("lora_vs_head_json")
        if lora_data:
            plain = (lora_data.get("summary") or {}).get("plain_head") or {}
            lora = (lora_data.get("summary") or {}).get("lora") or {}
            st.success(f"Selected method: **{lora_data.get('selected_method')}** — {lora_data.get('selection_reason')}")
            st.dataframe(
                [
                    {
                        "Method": "Plain head",
                        "Trainable params": plain.get("trainable_params"),
                        "Mean val accuracy": f"{(plain.get('mean_val_accuracy') or 0) * 100:.2f}%",
                        "Mean train time": f"{(plain.get('mean_training_time_seconds') or 0):.3f} s",
                    },
                    {
                        "Method": "Dense LoRA (rank 8)",
                        "Trainable params": lora.get("trainable_params"),
                        "Mean val accuracy": f"{(lora.get('mean_val_accuracy') or 0) * 100:.2f}%",
                        "Mean train time": f"{(lora.get('mean_training_time_seconds') or 0):.3f} s",
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Comparison used training (2,562) and validation (363) splits only — never the frozen test set.")
        frozen_md = summary.get("champion_frozen_test_markdown")
        if frozen_md:
            st.markdown(frozen_md)
        lora_md = summary.get("lora_vs_head_markdown")
        if lora_md:
            with st.expander("Full LoRA vs Plain Head report"):
                st.markdown(lora_md)

    with tab_audit:
        st.subheader("Live approval & labelling audit log")
        try:
            events = api_get("/audit/logs?limit=200").get("events", [])
            if not events:
                st.info("No audit log events recorded yet.")
            else:
                st.dataframe(events, use_container_width=True, hide_index=True)
        except requests.RequestException as exc:
            st.error(f"Could not load audit log: {exc}")


st.set_page_config(page_title="Agentic MLOps Console", page_icon="🛠️", layout="wide")
inject_projector_styles()
active_page = render_sidebar()

if active_page == "Overview":
    render_overview()
elif active_page == "Try it":
    render_try_it()
elif active_page == "Incident":
    render_incident()
elif active_page == "Feedback":
    render_feedback()
elif active_page == "Results":
    render_results()
