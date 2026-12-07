"""Structured operational data: the site register and the (synthetic, historical) incident history."""
import csv

from .config import DATA_DIR


def load_sites():
    with open(DATA_DIR / "data" / "site_register.csv", encoding="utf-8") as f:
        return {r["site_id"]: r for r in csv.DictReader(f)}


def load_incidents():
    """Returns (incidents, duplicates). duplicates maps a repeated incident ID to the first ID with the same
    site, code, date and finding (the supplied data contains one such pair: INC-0021 / INC-0026)."""
    with open(DATA_DIR / "data" / "incident_history.csv", encoding="utf-8") as f:
        incidents = list(csv.DictReader(f))
    seen, duplicates = {}, {}
    for r in incidents:
        key = (r["site_id"], r["warning_code"], r["observed_date"], r["recorded_finding"])
        if key in seen:
            duplicates[r["incident_id"]] = seen[key]
        seen.setdefault(key, r["incident_id"])
    return incidents, duplicates
