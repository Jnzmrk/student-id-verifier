"""Enrollment lookup against registrar records.
The MVP reads a CSV export. In production, replace lookup() with a call to your
university's student information system (SIS) or registrar API."""
import csv

import config
from extractor import norm, similar


def lookup(student_id, full_name, academic_year):
    if not config.ENROLLMENT_CSV:
        return {"available": False}
    with open(config.ENROLLMENT_CSV, newline="", encoding="utf-8") as f:
        row = next((r for r in csv.DictReader(f) if norm(r["student_id"]) == norm(student_id)), None)
    if row is None:
        return {"available": True, "found": False}
    return {
        "available": True,
        "found": True,
        "name_match": similar(row["full_name"], full_name) >= config.TEXT_MATCH_RATIO,
        "active": (row["status"].strip().lower() == "enrolled"
                   and row["academic_year"].strip() == academic_year),
    }
