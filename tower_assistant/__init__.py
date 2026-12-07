"""Tower Site Assistant: a read-only LangChain agent over technical knowledge, visual evidence and operational data."""
import os

from .agent import build_agent, run_agent
from .config import get_setting, load_local_env, model_names
from .knowledge import Knowledge
from .records import load_incidents, load_sites
from .tools import build_tools
from .vision import Vision


class TowerSiteAssistant:
    """Loads all data once; `ask()` answers one question with its tool trace."""

    def __init__(self):
        load_local_env()
        key = get_setting("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY is not set (Streamlit secret or environment variable).")
        os.environ["GOOGLE_API_KEY"] = key                     # read by langchain-google-genai
        self.models = model_names()
        self.sites = load_sites()
        self.incidents, self.duplicates = load_incidents()
        self.vision = Vision(self.sites)
        self.knowledge = Knowledge(get_setting("MODULE8_EMBEDDING_MODEL"), self.sites)
        self.tools = build_tools(self.knowledge, self.vision, self.sites, self.incidents, self.duplicates)
        self.agent = build_agent(self.models, self.tools)

    def ask(self, question, site_id=None, image_path=None):
        return run_agent(self.agent, self.vision.artifact_by_path, question, site_id, image_path)


__all__ = ["TowerSiteAssistant"]
