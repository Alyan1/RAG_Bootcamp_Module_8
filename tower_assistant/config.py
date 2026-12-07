"""Settings, paths and shared ID patterns.

Settings come from Streamlit secrets when running on Streamlit Community Cloud, otherwise from
environment variables (a local `.env` file is loaded for development). Secrets are never written to disk.
"""
import os
import re
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "workshop_data"          # runtime copy of Tower_Site_Workshop (no evaluation files)

DEFAULTS = {
    "MODULE8_CHAT_MODEL": "gemini-3.5-flash",
    "MODULE8_FALLBACK_CHAT_MODELS": "gemini-3.5-flash-lite,gemini-3.1-flash-lite",
    "MODULE8_EMBEDDING_MODEL": "gemini-embedding-001",
    "MAX_QUESTIONS_PER_SESSION": "15",
    "MAX_QUESTIONS_PER_HOUR": "60",
}


def get_setting(name, default=None):
    """Streamlit secret -> environment variable -> built-in default."""
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:                    # not running under Streamlit, or no secrets file
        pass
    return os.environ.get(name, DEFAULTS.get(name, default))


def load_local_env():
    """For local development only: read the first .env found in this folder or its parents."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for folder in [APP_DIR, *APP_DIR.parents]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env", override=False)
            return


def model_names():
    primary = get_setting("MODULE8_CHAT_MODEL")
    fallbacks = [m.strip() for m in get_setting("MODULE8_FALLBACK_CHAT_MODELS").split(",") if m.strip()]
    return [primary, *[m for m in fallbacks if m != primary]]


KNOWN_MODELS = {"NS-200", "NS-220", "GL-100"}
KNOWN_CODES = {"A-17", "A-71", "A-18", "H-08", "P-04"}
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
CODE_RE = re.compile(r"\b([AHP]-\d{2})\b")
SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ID_RE = re.compile(r"\b(?:(?:EM|TG|SOP)-\d{2}(?:#c\d+)?|INC-\d{4}|(?:PANEL|DIAG)-\d{3}|(?:LHR|KHI|ISB|MUX)-\d{3})\b")
STOPWORDS = set("a an the and or of to in on for is are be it its this that with by as at from i my me we you your "
                "can do does did not what which how why when should will would has have there here s t".split())


def tokenize(text):
    """Lower-case, drop punctuation and filler words, keep codes such as a-17 or ns-200 as one token."""
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in STOPWORDS]
