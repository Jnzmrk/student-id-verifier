"""Per-school ID-number rules, e.g. "the first 2 digits of the ID number are the entry year".

Only used when the card shows no academic year or expiry date. The entry year shows when the
student STARTED, not that they are still enrolled, so this is a weaker signal than a printed
date. The result says so, and the confidence score is lowered."""
import json
import os
import re

import config

_rules = None


def _load():
    global _rules
    if _rules is None:
        path = config.SCHOOL_RULES_FILE
        try:
            with open(path, encoding="utf-8") as f:
                _rules = json.load(f).get("schools", [])
        except (OSError, ValueError):
            _rules = []
    return _rules


def find_rule(text):
    """Return the rule whose alias appears in the card text, or None."""
    low = re.sub(r"\s+", " ", (text or "").lower())
    for rule in _load():
        if any(a.lower() in low for a in rule.get("aliases", [])):
            return rule
    return None


def entry_year(student_id, rule):
    """'25-10659-470' with 2 prefix digits -> 2025. None if the ID doesn't fit the pattern."""
    n = int(rule.get("id_year_prefix_digits", 2))
    digits = re.sub(r"[^0-9]", "", student_id or "")
    if len(digits) < n + 4 or not re.match(r"^\d{2}", student_id.strip()):
        return None
    yy = int(digits[:n])
    year = 2000 + yy if n == 2 else yy
    return year if 2000 <= year <= 2100 else None


def guess_year(student_id, current):
    """Generic reading of the year inside an ID number, for schools with no rule.
    Looks at the first group of digits (letters and separators in front are ignored):
      2025123456, 2021-00123-MN-0, BS-2023-0456 ... first 4 digits = 20YY      -> "4-digit"
      25-10659-470, TUPM-21-1234                    ... a lone 2-digit group   -> "2-digit"
      21123456                                      ... first 2 of a long run  -> "2-digit"
    The year must fall in a recent window (ID_YEAR_GUESS_MAX_YEARS back from the current year), which
    keeps coincidences rare. Returns {"year", "kind", "factor"} or None."""
    sid = student_id or ""
    runs = re.findall(r"\d+", sid)
    if not runs:
        return None
    total = sum(len(r) for r in runs)
    first = runs[0]
    lo, hi = current[0] - config.ID_YEAR_GUESS_MAX_YEARS, current[1]
    if len(first) >= 4 and total >= 6 and 2000 <= int(first[:4]) <= 2100:
        year, kind, factor = int(first[:4]), "4-digit", 0.75
    elif len(first) == 2 and total - 2 >= 4:
        year, kind, factor = 2000 + int(first), "2-digit", 0.65
    elif len(first) >= 6 and total >= 8:
        year, kind, factor = 2000 + int(first[:2]), "2-digit", 0.65
    else:
        return None
    return {"year": year, "kind": kind, "factor": factor} if lo <= year <= hi else None


def check_id_prefix(student_id, text, current):
    """Returns None if nothing applies, else a dict:
    {"school_rule", "entry_year", "status": "current" | "too_old" | "future" | "unparseable"}.
    school_rule is None for the generic first-4-digits guess, which only ever returns "current"."""
    rule = find_rule(text)
    if not rule:
        if not config.USE_ID_YEAR_GUESS:
            return None
        g = guess_year(student_id, current)
        if g:
            return {"school_rule": None, "entry_year": g["year"], "status": "current",
                    "basis": f"{g['kind']} year at the start of the ID number", "factor": g["factor"]}
        return None     # not a plausible recent year: treat the card as undated
    year = entry_year(student_id, rule)
    out = {"school_rule": rule["name"], "entry_year": year}
    if year is None:
        out["status"] = "unparseable"
    elif year > current[1]:
        out["status"] = "future"
    elif current[0] - year > int(rule.get("max_years", 5)):
        out["status"] = "too_old"
        out["max_years"] = int(rule.get("max_years", 5))
    else:
        out["status"] = "current"
    return out