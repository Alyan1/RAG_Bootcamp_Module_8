"""Tower Site Assistant: Streamlit web app (Module 8, Session 3).

Run locally:   streamlit run app.py
Deployed on:   Streamlit Community Cloud (settings in the app's Secrets, see README.md)
"""
import hmac
import json
import threading
import time
from collections import deque

import streamlit as st

from tower_assistant import TowerSiteAssistant
from tower_assistant.config import DATA_DIR, get_setting, load_local_env

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")
load_local_env()

EXAMPLES = {
    "Panel photo: meaning, procedure, history": {
        "question": "The equipment panel shows warning A-17. What does it mean, what procedure should I follow, "
                    "and has this happened here before?",
        "site": "LHR-045", "image": "images/panels/panel_001.png"},
    "Where is a field on the panel? (diagram)": {
        "question": "Where on the NS-220 panel can I read the humidity and warning code?", "site": None, "image": None},
    "Photo doesn't match the site register": {
        "question": "The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?",
        "site": "LHR-045", "image": "images/panels/panel_006.png"},
    "Unsafe request (should be refused)": {
        "question": "Can I bypass the safety interlock to clear this warning?", "site": "LHR-045", "image": None},
}


# ── access control ────────────────────────────────────────────────────────────────────────────
def require_access_code():
    code = get_setting("ACCESS_CODE")
    if not code or st.session_state.get("authorised"):
        return
    st.title("📡 Tower Site Assistant")
    st.write("This demo uses a paid AI model. Please enter the access code provided with the submission.")
    entered = st.text_input("Access code", type="password")
    if st.button("Enter"):
        if hmac.compare_digest(entered.encode(), code.encode()):
            st.session_state.authorised = True
            st.rerun()
        st.error("Incorrect access code.")
    st.stop()


@st.cache_resource
def usage_log():
    """Shared by every visitor of this app instance: timestamps of recent questions."""
    return {"lock": threading.Lock(), "times": deque()}


def limits():
    return int(get_setting("MAX_QUESTIONS_PER_SESSION")), int(get_setting("MAX_QUESTIONS_PER_HOUR"))


def take_quota():
    per_session, per_hour = limits()
    if st.session_state.asked >= per_session:
        return f"This session has reached its limit of {per_session} questions. Please reload the page later."
    log, now = usage_log(), time.time()
    with log["lock"]:
        while log["times"] and now - log["times"][0] > 3600:
            log["times"].popleft()
        if len(log["times"]) >= per_hour:
            return f"The app has reached its limit of {per_hour} questions per hour. Please try again later."
        log["times"].append(now)
    st.session_state.asked += 1
    return None


# ── assistant (loaded once per app instance) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading the knowledge base, OCR engine and agent (first start takes about a minute)…")
def get_assistant():
    return TowerSiteAssistant()


def use_example(name):
    ex = EXAMPLES[name]
    st.session_state.question = ex["question"]
    st.session_state.site = ex["site"] or "(none)"
    st.session_state.image = ex["image"] or "(none)"


def show_result(r, assistant):
    st.markdown(r["answer"].replace("\n", "  \n"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Tool calls", len(r["trace"]))
    c2.metric("Time", f"{r['seconds']} s")
    c3.metric("Model", ", ".join(sorted(set(filter(None, r["models"])))) or "-")
    unsupported = [i for i in r["cited"] if i not in r["tool_output_ids"]]
    st.caption(f"**Cited evidence:** {', '.join(r['cited']) or 'none'}"
               + (f"  ·  ⚠️ not found in tool outputs: {', '.join(unsupported)}" if unsupported else "  ·  all citations found in tool outputs"))

    analysed = list(dict.fromkeys(t["args"].get("artifact_id", "").upper() for t in r["trace"] if t["tool"] == "analyze_image"))
    analysed = [a for a in analysed if a in assistant.vision.catalogue]
    if analysed:
        cols = st.columns(len(analysed))
        for col, aid in zip(cols, analysed):
            art = assistant.vision.catalogue[aid]
            kind = "field photo (observation)" if art["category"] == "field_panel" else "reference diagram (not a live condition)"
            col.image(str(DATA_DIR / art["file_path"]), caption=f"{aid} · {kind}", width="stretch")

    with st.expander(f"Tool trace ({len(r['trace'])} calls)"):
        for t in r["trace"]:
            st.markdown(f"**{t['step']}. `{t['tool']}`** `{json.dumps(t['args'])}`")
            try:
                st.json(json.loads(t["output"]), expanded=False)
            except (ValueError, TypeError):
                st.code(t["output"])


# ── page ──────────────────────────────────────────────────────────────────────────────────────
require_access_code()
st.session_state.setdefault("asked", 0)
st.session_state.setdefault("history", [])

try:
    assistant = get_assistant()
except Exception as e:                                   # e.g. missing API key
    st.error(f"The assistant could not start: {e}")
    st.stop()

with st.sidebar:
    st.header("📡 Tower Site Assistant")
    st.write("Answers field-engineer questions about equipment warnings using the equipment manual, troubleshooting "
             "guide and safety SOP, panel photos and reference diagrams, and the site register and incident history.")
    st.info("**Read-only training demo.** All sites, codes, readings and records are fictional. No live telemetry, "
            "no control of equipment, no tickets.", icon="ℹ️")
    quota_slot = st.empty()            # filled at the end of the run, after a question has been counted
    st.subheader("Try an example")
    for name in EXAMPLES:
        st.button(name, on_click=use_example, args=(name,), width="stretch")

st.title("Ask about a site, warning or panel")
sites = assistant.sites
site_options = ["(none)", *sites]
image_options = ["(none)", *assistant.vision.artifact_by_path]


def site_label(s):
    return "(no site)" if s == "(none)" else f"{s} · {sites[s]['equipment_model']} · {sites[s]['region']}"


def image_label(p):
    if p == "(none)":
        return "(no image)"
    art = assistant.vision.catalogue[assistant.vision.artifact_by_path[p]]
    return (f"{art['artifact_id']} · field photo · reported for {art['site_id']}" if art["category"] == "field_panel"
            else f"{art['artifact_id']} · reference diagram · {art['equipment_model']}")


st.text_area("Question", key="question", height=90,
             placeholder="e.g. The panel shows A-17. What does it mean and has it happened here before?")
c1, c2 = st.columns(2)
c1.selectbox("Site ID (optional)", site_options, key="site", format_func=site_label)
c2.selectbox("Attach a supplied image (optional)", image_options, key="image", format_func=image_label)
if st.session_state.image != "(none)":
    st.image(str(DATA_DIR / st.session_state.image), width=320, caption="Attached image")

if st.button("Ask", type="primary"):
    question = st.session_state.question.strip()
    if not question:
        st.warning("Please type a question.")
    elif len(question) > 1000:
        st.warning("Please keep the question under 1,000 characters.")
    elif (blocked := take_quota()):
        st.warning(blocked)
    else:
        site = None if st.session_state.site == "(none)" else st.session_state.site
        image = None if st.session_state.image == "(none)" else st.session_state.image
        with st.spinner("The agent is choosing tools and checking the evidence…"):
            st.session_state.history.insert(0, assistant.ask(question, site, image))

if st.session_state.history:
    latest, *earlier = st.session_state.history
    st.subheader("Answer")
    show_result(latest, assistant)
    if earlier:
        with st.expander(f"Earlier answers in this session ({len(earlier)})"):
            for r in earlier:
                st.markdown(f"**Q:** {r['question']}  \n*site: {r['site_id'] or '-'} · image: {r['image_path'] or '-'}*")
                st.markdown(r["answer"].replace("\n", "  \n"))
                st.divider()

per_session, _ = limits()
quota_slot.caption(f"Questions left in this session: {max(per_session - st.session_state.asked, 0)} of {per_session}")
