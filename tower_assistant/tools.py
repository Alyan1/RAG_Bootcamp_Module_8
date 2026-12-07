"""The five read-only tools the agent can call. Every tool validates its inputs and returns JSON;
validation problems come back as {"error": ...} so the agent can recover instead of crashing."""
import json
from typing import Optional

from langchain_core.tools import tool

from .config import CODE_RE, KNOWN_MODELS, SITE_RE


def err(msg):
    return json.dumps({"error": msg})


def build_tools(knowledge, vision, sites, incidents, duplicates):

    @tool
    def search_knowledge(query: str, equipment_model: Optional[str] = None, warning_code: Optional[str] = None) -> str:
        """Search the equipment manual (EM), troubleshooting guide (TG) and safety SOP (SOP).
        Pass the exact equipment_model (NS-200, NS-220 or GL-100) and warning_code (e.g. A-17) whenever known:
        the same code means different things on different models. Returns sections with section_id and chunk_id."""
        if equipment_model and equipment_model not in KNOWN_MODELS:
            return err(f"unknown equipment_model {equipment_model!r}; known: {sorted(KNOWN_MODELS)}")
        if warning_code and not CODE_RE.fullmatch(warning_code):
            return err(f"invalid warning_code format {warning_code!r}")
        docs, tq = knowledge.advanced_retrieve(query, model=equipment_model, code=warning_code)
        return json.dumps({"query_used": tq["query"], "model_filter": tq["model"],
                           "results": [{"chunk_id": d.metadata["chunk_id"], "section_id": d.metadata["section_id"],
                                        "source_file": d.metadata["source_file"], "revision": d.metadata["revision"],
                                        "text": d.page_content} for d in docs]})

    @tool
    def analyze_image(artifact_id: str) -> str:
        """Read a catalogued image by artifact ID. PANEL-xxx = field photo: returns the VISIBLE model label, warning code
        and reading at capture time. DIAG-xxx = reference diagram: returns its field labels (reference only)."""
        artifact_id = artifact_id.strip().upper()
        if artifact_id not in vision.catalogue:
            return err(f"unknown artifact_id {artifact_id!r}; use search_artifacts to find one")
        try:
            return json.dumps(vision.read_panel(artifact_id) if artifact_id.startswith("PANEL") else vision.read_diagram(artifact_id))
        except PermissionError as e:
            return err(str(e))

    @tool
    def search_artifacts(query: str, equipment_model: Optional[str] = None, category: Optional[str] = None) -> str:
        """Search the artifact catalogue (metadata only). category: 'reference_diagram' or 'field_panel'.
        Use it to find the reference diagram for a model, then analyze_image to read it."""
        if equipment_model and equipment_model not in KNOWN_MODELS:
            return err(f"unknown equipment_model {equipment_model!r}")
        if category and category not in {"reference_diagram", "field_panel"}:
            return err("category must be 'reference_diagram' or 'field_panel'")
        return json.dumps({"matches": vision.find_artifacts(query, equipment_model, category)})

    @tool
    def lookup_site(site_id: str) -> str:
        """Return the site register record (region, recorded equipment model, asset ID, site type) for a site ID like LHR-045."""
        site_id = site_id.strip().upper()
        if not SITE_RE.fullmatch(site_id):
            return err(f"invalid site_id format {site_id!r}; expected e.g. LHR-045")
        if site_id not in sites:
            return err(f"{site_id} is not in the supplied site register")
        return json.dumps(sites[site_id] | {"note": "Recorded installation; a photo may show something different."})

    @tool
    def get_incident_history(site_id: str, warning_code: Optional[str] = None, equipment_model: Optional[str] = None) -> str:
        """Historical incidents (synthetic records, NOT live data) for ONE exact site, optionally filtered by warning code and model.
        Only same-site, same-code records count as recurrences."""
        site_id = site_id.strip().upper()
        if not SITE_RE.fullmatch(site_id) or site_id not in sites:
            return err(f"site_id {site_id!r} is not in the supplied site register")
        if warning_code and not CODE_RE.fullmatch(warning_code):
            return err(f"invalid warning_code format {warning_code!r}")
        rows = [r for r in incidents if r["site_id"] == site_id
                and (not warning_code or r["warning_code"] == warning_code)
                and (not equipment_model or r["equipment_model"] == equipment_model)]
        out = {"site_id": site_id, "filters": {"warning_code": warning_code, "equipment_model": equipment_model},
               "match_count": len(rows), "matches": sorted(rows, key=lambda r: r["observed_date"]),
               "possible_duplicates": {i: duplicates[i] for i in (r["incident_id"] for r in rows) if i in duplicates},
               "note": "Historical records are not live telemetry and do not establish the cause of a new incident."}
        if not rows:
            out["no_match"] = "No matching record exists in the supplied dataset (this does not prove the event never occurred)."
            out["other_incidents_at_site_NOT_matching"] = [{k: r[k] for k in ("incident_id", "warning_code", "observed_date", "status")}
                                                             for r in incidents if r["site_id"] == site_id]
        return json.dumps(out)

    return [search_knowledge, analyze_image, search_artifacts, lookup_site, get_incident_history]
