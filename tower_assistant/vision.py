"""Visual evidence: panel OCR (RapidOCR + normalisation + validation), diagram labels, artifact catalogue search.

File access is limited to the nine catalogued images (an allowlist of resolved paths inside workshop_data/images).
"""
import json
import re

from .config import CODE_RE, DATA_DIR, KNOWN_CODES, KNOWN_MODELS, MODEL_RE, tokenize


class Vision:
    def __init__(self, sites):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr_engine = RapidOCR()
        self.sites = sites
        with open(DATA_DIR / "data" / "artifact_catalogue.json", encoding="utf-8") as f:
            self.catalogue = {a["artifact_id"]: a for a in json.load(f)}
        self.images_root = (DATA_DIR / "images").resolve()
        self.allowed = {(DATA_DIR / a["file_path"]).resolve() for a in self.catalogue.values()}
        self.artifact_by_path = {a["file_path"]: a["artifact_id"] for a in self.catalogue.values()}

    # ── file access ───────────────────────────────────────────────────────────────────────────
    def safe_path(self, artifact):
        path = (DATA_DIR / artifact["file_path"]).resolve()
        if path not in self.allowed or not path.is_relative_to(self.images_root):
            raise PermissionError(f"{artifact['file_path']} is outside the supplied artifacts")
        return path

    # ── OCR ───────────────────────────────────────────────────────────────────────────────────
    def ocr_lines(self, path):
        result, _ = self.ocr_engine(str(path))
        lines = [{"text": t, "conf": round(float(c), 3), "x": round(b[0][0]), "y": round(sum(p[1] for p in b) / 4)}
                 for b, t, c in (result or [])]
        return sorted(lines, key=lambda l: (l["y"] // 20, l["x"]))

    @staticmethod
    def fix_id(text):
        """Undo OCR confusions inside identifiers: letter O -> 0 and l/I -> 1 after a hyphen, spaces around hyphens."""
        text = re.sub(r"\s*-\s*", "-", text)
        return re.sub(r"(?<=-)([0-9OoIl]{2,3})\b", lambda m: m.group(1).translate(str.maketrans("OoIl", "0011")), text)

    def match_site(self, raw):
        """OCR may read 'KHI' as 'KHl': match on the 3 digits, then accept the register site whose letters agree."""
        m = re.search(r"([A-Za-z]{3})-?(\d{3})", raw or "")
        if not m:
            return None
        letters = m.group(1).upper().replace("L", "I") if m.group(1)[2] in "lI" else m.group(1).upper()
        return next((s for s in self.sites if s.endswith(m.group(2)) and s[:3] in {letters, m.group(1).upper()}), None)

    def read_panel(self, artifact_id):
        art = self.catalogue[artifact_id]
        lines = self.ocr_lines(self.safe_path(art))
        text = self.fix_id(" | ".join(l["text"] for l in lines))
        model = next((m for m in MODEL_RE.findall(text) if m in KNOWN_MODELS), None)
        code = next((c for c in CODE_RE.findall(text) if c in KNOWN_CODES), None)
        reading = re.search(r"\b(TEMP|HUMIDITY|SUPPLY|COOLING)\s*:\s*([^|]*)", text)
        label, value = (reading.group(1), reading.group(2).strip()) if reading else (None, None)
        if value is not None and re.fullmatch(r"[-\s]*", value):
            value = None                                            # blank or '--' = no reading
        value = re.sub(r"(\d)\s*(C|%RH)\b", r"\1 \2", value) if value else value
        caption = re.search(r"Reported site:\s*([^|]+)", text)
        site = self.match_site(caption.group(1)) if caption else None
        return {
            "artifact_id": artifact_id, "category": art["category"], "file_path": art["file_path"],
            "visible": {"model_label": model or "UNREADABLE", "warning_code": code or "UNREADABLE",
                        "reading": f"{label}: {value}" if value else
                                   f"{label}: unavailable (blank/dashed display)" if label else "UNREADABLE",
                        "advisory_indicator_text": "ADVISORY" if re.search(r"\|\s*ADVISORY\s*(\||$)", text) else "not visible",
                        "reported_site_caption": site or "UNREADABLE"},
            "ocr_min_confidence": min(l["conf"] for l in lines), "ocr_raw": [l["text"] for l in lines],
            "note": "Field observation at capture time only; not a live reading. Indicator colour is not read by OCR."}

    def read_diagram(self, artifact_id):
        art = self.catalogue[artifact_id]
        lines = self.ocr_lines(self.safe_path(art))
        return {"artifact_id": artifact_id, "category": art["category"], "file_path": art["file_path"],
                "equipment_model": art["equipment_model"],
                "labels_top_to_bottom": [f"{'left' if l['x'] < 300 else 'right' if l['x'] > 1000 else 'panel'}: {l['text']}"
                                         for l in lines],
                "note": "Reference diagram: shows where fields appear; NOT evidence of any installed unit's current condition."}

    # ── catalogue search ──────────────────────────────────────────────────────────────────────
    def find_artifacts(self, query, equipment_model=None, category=None, k=3):
        q = set(tokenize(query))
        scored = []
        for a in self.catalogue.values():
            if (equipment_model and a["equipment_model"] != equipment_model) or (category and a["category"] != category):
                continue
            words = set(tokenize(" ".join([a["artifact_id"], a["category"], a["equipment_model"], a["description"], *a["tags"]])))
            scored.append((len(q & words), a["artifact_id"]))
        keys = ("artifact_id", "category", "equipment_model", "description", "site_id", "file_path")
        return [{k_: self.catalogue[aid][k_] for k_ in keys} for s, aid in sorted(scored, reverse=True)[:k] if s > 0]
