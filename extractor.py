"""Rule-based field extraction from OCR text lines. Transparent and easy to tune."""
import calendar
import re
from datetime import datetime
from difflib import SequenceMatcher

from dateutil import parser as dateparser

import config

YEAR_RANGE = re.compile(r"\b(20\d{2})\s*[-/–—]\s*(20\d{2}|\d{2})\b")
DATE_RE = re.compile(
    r"\b(\d{4}[/.-]\d{1,2}[/.-]\d{1,2}"           # 2027-06-30
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"           # 06/30/2027
    r"|\d{1,2}[/.-]\d{4}"                         # 06/2027
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"      # 30 Jun 2027
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"      # June 30, 2027
    r"|[A-Za-z]{3,9}\.?\s+\d{4})\b"               # June 2027
)
MONTH_ONLY = re.compile(r"^(\d{1,2}[/.-]\d{4}|[A-Za-z]{3,9}\.?\s+\d{4})$")
EXPIRY_LABEL = re.compile(
    r"\b(exp(iry|ires|iration)?|valid\s*(until|thru|through|till|to)|good\s*thru|validity)\b", re.I)
ID_LABEL = re.compile(
    r"\b(student\s*(id|no|number|#)|id\s*(no|number|#)|matric(ulation)?\s*(no|number)?"
    r"|reg(istration)?\s*(no|number)|card\s*(no|number))(?![a-z])\.?\s*[:#]?", re.I)
ID_TOKEN = re.compile(r"\b[A-Z0-9][A-Z0-9-]{3,18}[A-Z0-9]\b")
NAME_LABEL = re.compile(r"^\s*(full\s*|student\s*)?name\s*[:.-]?\s*(?P<v>.*)$", re.I)
STUDENT_NAME_LABEL = re.compile(
    r"^\s*(student'?s?\s*name|name\s*of\s*(the\s*)?student)\s*[:.-]?\s*(?P<v>.*)$", re.I)
# Emergency-contact sections (common on card backs) hold a parent's or guardian's name and phone.
EMERGENCY_RE = re.compile(r"\b(emergency|guardian|parents?|notify|contact\s*person|relationship"
                          r"|mother|father|spouse|relative)\b", re.I)
EMERGENCY_SECTION_LINES = 4
# Words that mark a sentence ("If found, please return to the school office"), not a school name.
SENTENCE_WORDS = {"if", "found", "return", "returned", "please", "property", "this", "card", "lost",
                  "loss", "must", "should", "notify", "surrender", "office", "signature", "valid",
                  "holder", "bearer", "is", "are", "not", "non", "transferable", "issued", "only", "use"}
SCHOOL_RE = re.compile(r"\b(univ\w*|college|school|institute|academy|polytechnic)\b", re.I)
STOP_WORDS = {
    "student", "card", "id", "identity", "university", "college", "school", "institute",
    "academy", "valid", "until", "expires", "exp", "date", "birth", "signature", "year",
    "academic", "faculty", "department", "program", "course", "issued", "no", "number",
    "library", "campus", "registrar", "office", "property", "bachelor", "science", "arts",
    "engineering", "passport", "license", "driver", "if", "found", "return", "the", "of",
}
PARTICLES = {"de", "da", "del", "la", "van", "von", "bin", "binti", "al", "le", "di"}


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def similar(a, b):
    """Fuzzy match 0-1, tolerant of word order and of one string containing the other."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if (na in nb or nb in na) and min(len(na), len(nb)) / max(len(na), len(nb)) > 0.5:
        return 1.0
    sa = "".join(sorted(re.findall(r"[A-Z0-9]+", str(a).upper())))
    sb = "".join(sorted(re.findall(r"[A-Z0-9]+", str(b).upper())))
    return max(SequenceMatcher(None, na, nb).ratio(), SequenceMatcher(None, sa, sb).ratio())


def _academic_years(text):
    years = []
    for m in YEAR_RANGE.finditer(text):
        start, end = int(m.group(1)), m.group(2)
        end = int(end) if len(end) == 4 else start // 100 * 100 + int(end)
        if end == start + 1:            # filters out dates like 2027-06-30
            years.append((start, end))
    return years


def parse_academic_year(text):
    """'2026-2027' or 'AY 2026/27' -> (2026, 2027); anything else -> None."""
    found = _academic_years(text or "")
    return found[0] if found else None


def _parse_date(s):
    try:
        d = dateparser.parse(s, dayfirst=config.DATE_DAYFIRST, default=datetime(2000, 1, 1)).date()
    except (ValueError, OverflowError, TypeError):
        return None
    if MONTH_ONLY.match(s.strip()):     # "June 2027" means the end of that month
        d = d.replace(day=calendar.monthrange(d.year, d.month)[1])
    return d if 2000 <= d.year <= 2100 else None


def _expiration(lines):
    for i, line in enumerate(lines):
        m = EXPIRY_LABEL.search(line)
        if not m:
            continue
        for chunk in (line[m.end():], lines[i + 1] if i + 1 < len(lines) else ""):
            for dm in DATE_RE.finditer(chunk):
                d = _parse_date(dm.group(0))
                if d:
                    return d
    return None


def _id_token(text):
    for tok in ID_TOKEN.findall(text.upper()):
        if (sum(c.isdigit() for c in tok) >= 4 and not YEAR_RANGE.fullmatch(tok)
                and not DATE_RE.fullmatch(tok)):
            return tok
    return None


def _student_id(lines, strict):
    for i, line in enumerate(lines):
        m = ID_LABEL.search(line)
        if m:
            for chunk in (line[m.end():], lines[i + 1] if i + 1 < len(lines) else ""):
                tok = _id_token(chunk)
                if tok:
                    return tok
    if strict:                          # back side: only trust labelled numbers
        return None
    for line in lines:
        if not (DATE_RE.search(line) or YEAR_RANGE.search(line) or EXPIRY_LABEL.search(line)):
            tok = _id_token(line)
            if tok:
                return tok
    return None


def _looks_like_name(s):
    words = s.replace(",", " ").split()
    if not 2 <= len(words) <= 4 or any(ch.isdigit() for ch in s):
        return False
    for w in words:
        lw = w.lower().strip(".-'")
        if lw in STOP_WORDS or not re.fullmatch(r"[^\W\d_][\w.'-]*", w):
            return False
        if not (w[0].isupper() or lw in PARTICLES):
            return False
    return True


def _skip_emergency(lines):
    """Drop emergency-contact sections so a guardian's name or phone isn't read as the student's."""
    kept, skip = [], 0
    for line in lines:
        if EMERGENCY_RE.search(line):
            skip = EMERGENCY_SECTION_LINES
            continue
        if skip and not ID_LABEL.search(line):   # a student-number line ends the section
            skip -= 1
            continue
        skip = 0 if ID_LABEL.search(line) else skip
        kept.append(line)
    return kept


def _name(lines, strict):
    # The back (strict) only counts an explicit "Student Name" label; a bare "Name:" there
    # is usually the emergency contact.
    label = STUDENT_NAME_LABEL if strict else NAME_LABEL
    for i, line in enumerate(lines):
        m = label.match(line)
        if m:
            cand = m.group("v").strip() or (lines[i + 1] if i + 1 < len(lines) else "")
            if _looks_like_name(cand):
                return " ".join(cand.split())
    if strict:
        return None
    for line in lines:                  # fallback: first line that looks like a person's name
        if _looks_like_name(line) and not SCHOOL_RE.search(line):
            return " ".join(line.split())
    return None


def _looks_like_school(line):
    words = re.findall(r"[^\W\d_]+", line.lower())
    return bool(SCHOOL_RE.search(line) and not YEAR_RANGE.search(line)
                and not re.search(r"\bschool\s*year\b", line, re.I)
                and 2 <= len(words) <= 10 and not SENTENCE_WORDS & set(words))


def _school(lines):
    for line in lines:
        if _looks_like_school(line):
            return " ".join(line.split()).strip(" .,;:")
    return None


def extract_fields(lines, strict=False):
    """strict=True (used for the back) only accepts labelled names and ID numbers."""
    years = _academic_years("\n".join(lines))
    latest = max(years) if years else None
    person_lines = _skip_emergency(lines)
    return {
        "full_name": _name(person_lines, strict),
        "student_id": _student_id(person_lines, strict),
        "school": _school(lines),
        "academic_year": f"{latest[0]}-{latest[1]}" if latest else None,
        "expiration_date": _expiration(lines),
    }
