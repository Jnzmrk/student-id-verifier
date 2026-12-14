"""Verification pipeline and decision logic.
Entry point: verify(front_path, back_path) -> dict (the JSON result).
Checks run in order; the first failing check decides the outcome."""
import re
from datetime import date

import cv2
from PIL import Image

import config
from classifier import classify
from enrollment import lookup
from extractor import extract_fields, norm, parse_academic_year, similar
from forensics import forensics_check, load_image, near_duplicate, quality_check
from ocr import run_ocr
from school_rules import check_id_prefix

CRITICAL_FIELDS = ("full_name", "student_id", "school")


def _result(code, confidence, reason, manual, doc_type="Unknown", details=None, verified=False):
    out = {
        "verified": verified,
        "confidence_score": int(max(0, min(100, round(confidence)))),
        "document_type": doc_type,
        "reason_classification": code,
        "reason": reason,
        "requires_manual_review": manual,
    }
    if config.INCLUDE_DETAILS and details:
        out["details"] = details
    return out


def verify(front_path, back_path, ctx=None):
    """ctx (optional dict) receives the raw extracted fields for the caller to store; they are never in the JSON."""
    current = parse_academic_year(config.CURRENT_ACADEMIC_YEAR)
    if not current:
        raise ValueError("CURRENT_ACADEMIC_YEAR must look like '2026-2027'")
    if config.VERIFICATION_POLICY not in ("id_document", "registrar"):
        raise ValueError("VERIFICATION_POLICY must be 'id_document' or 'registrar'")
    missing = [side for side, p in (("front", front_path), ("back", back_path)) if not p]
    if missing:
        return _result("INVALID_OR_UNREADABLE_IMAGE", 100,
                       f"Both the front and back images are required (missing: {', '.join(missing)}).", False)
    sides = {}
    for side, path in (("front", front_path), ("back", back_path)):
        try:
            sides[side] = load_image(path)
        except FileNotFoundError:
            return _result("INVALID_OR_UNREADABLE_IMAGE", 100,
                           f"The {side} upload is no longer available. Upload the photo again.", False)
        except Exception:
            return _result("INVALID_OR_UNREADABLE_IMAGE", 100,
                           f"The {side} file could not be opened as an image. Use a JPG, PNG, WebP or "
                           "HEIC photo, not a PDF or a renamed file.", False)
    return _run_checks(sides, current, ctx if ctx is not None else {})


def _run_checks(sides, current, ctx):
    d = {}
    front_bgr, back_bgr = sides["front"][0], sides["back"][0]

    # 1. Image quality
    d["image_quality"] = {s: quality_check(bgr) for s, (bgr, _) in sides.items()}
    bad = [f"{s}: {', '.join(q['issues'])}" for s, q in d["image_quality"].items() if not q["ok"]]
    if bad:
        return _result("INVALID_OR_UNREADABLE_IMAGE", 90,
                       f"Image quality is too low ({'; '.join(bad)}). Retake the photos.", False, details=d)
    if near_duplicate(front_bgr, back_bgr):
        return _result("INVALID_OR_UNREADABLE_IMAGE", 95,
                       "The front and back uploads appear to be the same image.", False, details=d)

    # 2. OCR
    ocr = {s: run_ocr(bgr) for s, (bgr, _) in sides.items()}
    d["ocr"] = {s: {k: o[k] for k in ("engine", "chars", "mean_conf")} for s, o in ocr.items()}
    total = ocr["front"]["chars"] + ocr["back"]["chars"]
    ocr_conf = sum(o["mean_conf"] * o["chars"] for o in ocr.values()) / max(total, 1)
    if ocr["front"]["chars"] < config.MIN_OCR_CHARS or ocr_conf < config.MIN_OCR_CONF:
        return _result("INVALID_OR_UNREADABLE_IMAGE", 85,
                       "The text on the ID could not be read reliably. Retake the photos flat, "
                       "in focus and without glare.", False, details=d)

    # 3. Document type
    text = "\n".join(ocr["front"]["lines"] + ocr["back"]["lines"])
    front_rgb = Image.fromarray(cv2.cvtColor(front_bgr, cv2.COLOR_BGR2RGB))
    doc_type, cls_conf, d["classification"] = classify(front_rgb, text)
    if doc_type != "Student ID" and cls_conf >= config.CLASSIFY_REJECT:
        return _result("INVALID_DOCUMENT_TYPE", 100 * cls_conf,
                       f"The document appears to be a {doc_type}, not a student ID.", False, doc_type, d)
    if doc_type != "Student ID" or cls_conf < config.CLASSIFY_ACCEPT:
        return _result("MANUAL_REVIEW_REQUIRED", 100 * cls_conf,
                       "The document type could not be determined with confidence.", True, doc_type, d)
    base = 100 * min(0.97, 0.6 * ocr_conf + 0.4 * cls_conf)

    # 4. Forgery / tampering screening
    d["forensics"] = {s: forensics_check(bgr, pil) for s, (bgr, pil) in sides.items()}
    edited = [f"{s} ({f['software_tag']})" for s, f in d["forensics"].items() if f["editing_software_detected"]]
    if edited:
        return _result("TAMPERED_DOCUMENT", 85,
                       f"Image metadata shows editing software was used: {', '.join(edited)}.", True, doc_type, d)
    flags = [f"{s}: {flag}" for s, f in d["forensics"].items() for flag in f["flags"]]
    if flags:
        return _result("POSSIBLE_FORGERY", 60,
                       f"Possible image manipulation ({'; '.join(flags)}).", True, doc_type, d)

    # 5. Field extraction and completeness
    front_f = extract_fields(ocr["front"]["lines"])
    back_f = extract_fields(ocr["back"]["lines"], strict=True)
    fields = {k: front_f[k] or back_f[k] for k in front_f}
    ctx["fields"] = fields
    d["extracted_fields"] = {"combined": _public(fields), "front": _public(front_f), "back": _public(back_f)}
    missing = [k for k in CRITICAL_FIELDS if not fields[k]]
    if len(missing) >= 2:
        return _result("INVALID_OR_UNREADABLE_IMAGE", base,
                       f"Required information could not be read: {', '.join(missing)}.", False, doc_type, d)
    if missing:
        return _result("MANUAL_REVIEW_REQUIRED", base * 0.7,
                       f"Some required information could not be read: {missing[0]}.", True, doc_type, d)

    # 6. Front/back consistency
    mismatches, minor = _compare_sides(front_f, back_f)
    if minor:
        d["minor_differences"] = minor
        base *= 0.9 ** len(minor)
    if mismatches:
        return _result("INCONSISTENT_ID_INFORMATION", base * 0.9,
                       f"Front and back do not match on: {', '.join(mismatches)}.", True, doc_type, d)

    # 6b. Does the back actually belong to this card?
    if config.BACK_CHECK != "off":
        back_check = _back_check(fields, back_f, ocr["back"])
        d["back_check"] = back_check
        if back_check["status"] == "unrelated" and config.BACK_CHECK == "review":
            return _result("MANUAL_REVIEW_REQUIRED", base * 0.6,
                           "The back image doesn't look like the back of this ID: it has no card text "
                           "and nothing that matches the front.", True, doc_type, d)
        if back_check["status"] != "confirmed":
            base *= 0.85
            d["back_note"] = "Nothing on the back could be matched to the front, so confidence is lower."

    # 7. Validity period
    ay = parse_academic_year(fields["academic_year"] or "")
    exp = fields["expiration_date"]
    if exp and exp < date.today():
        return _result("EXPIRED_ID", base, f"The ID expired on {exp.isoformat()}.", False, doc_type, d)
    if ay and ay < current:
        return _result("OUTDATED_STUDENT_ID", base,
                       f"The ID belongs to academic year {ay[0]}-{ay[1]}, not the current "
                       f"academic year {config.CURRENT_ACADEMIC_YEAR}.", False, doc_type, d)
    if ay and ay > current:
        return _result("MANUAL_REVIEW_REQUIRED", base * 0.6,
                       f"The ID's academic year ({ay[0]}-{ay[1]}) is later than the configured current "
                       f"year ({config.CURRENT_ACADEMIC_YEAR}).", True, doc_type, d)
    if not ay and not exp:
        # Undated card: some schools encode the entry year in the ID number (see data/school_rules.json).
        pre = (check_id_prefix(fields["student_id"], text, current)
               if config.USE_ID_PREFIX_RULES else None)
        if pre:
            d["id_number_rule"] = pre
            ctx["entry_year"] = pre.get("entry_year")
        if pre and pre["status"] == "current":
            if pre["school_rule"]:
                base *= 0.85    # weaker evidence than a printed date
                how = f"({pre['school_rule']} numbering)"
            else:
                base *= pre["factor"]   # a reading of the digits, weaker than a rule
                how = f"(read from the {pre['basis']}; this school has no numbering rule)"
            note = (f"The card has no date, but the ID number suggests the student started in "
                    f"{pre['entry_year']} {how}, which is within the "
                    f"expected study period. This shows when they started, not that they are still enrolled.")
            if config.VERIFICATION_POLICY == "id_document":
                return _result("VALID_STUDENT_ID", base, note, False, doc_type, d, verified=True)
            d["validity_note"] = note
        elif pre and pre["status"] == "too_old":
            return _result("MANUAL_REVIEW_REQUIRED", base * 0.6,
                           f"The ID number shows entry in {pre['entry_year']}, more than "
                           f"{pre['max_years']} years before {config.CURRENT_ACADEMIC_YEAR}. The student "
                           f"may have graduated or be a long-term student.", True, doc_type, d)
        elif pre and pre["status"] == "future":
            return _result("MANUAL_REVIEW_REQUIRED", base * 0.6,
                           f"The ID number shows entry in {pre['entry_year']}, which is after the "
                           f"configured current year.", True, doc_type, d)
        else:
            return _result("MANUAL_REVIEW_REQUIRED", base * 0.6,
                           "No academic year or expiration date was found, so the ID can't be confirmed "
                           "as current.", True, doc_type, d)

    # 8a. ID-document policy: the checks above are the whole verification
    if config.VERIFICATION_POLICY == "id_document":
        return _result("VALID_STUDENT_ID", base,
                       "All ID document checks passed. Enrollment was not checked against school records.",
                       False, doc_type, d, verified=True)

    # 8b. Registrar policy: school records must confirm current enrollment
    enr = lookup(fields["student_id"], fields["full_name"], config.CURRENT_ACADEMIC_YEAR)
    d["enrollment"] = enr
    if not enr["available"]:
        return _result("UNVERIFIED_STUDENT_STATUS", base,
                       "The ID passed all document checks, but no registrar records are connected, "
                       "so current enrollment cannot be confirmed.", True, doc_type, d)
    if not enr["found"]:
        return _result("UNVERIFIED_STUDENT_STATUS", base * 0.9,
                       "The student ID number was not found in registrar records.", True, doc_type, d)
    if not enr["name_match"]:
        return _result("INCONSISTENT_ID_INFORMATION", base * 0.9,
                       "The name on the ID does not match the registrar record for this ID number.",
                       True, doc_type, d)
    if not enr["active"]:
        return _result("UNVERIFIED_STUDENT_STATUS", base * 0.9,
                       f"Registrar records show no active enrollment for {config.CURRENT_ACADEMIC_YEAR}.",
                       True, doc_type, d)
    return _result("VALID_STUDENT_ID", base,
                   "All document checks passed and enrollment was confirmed in registrar records.",
                   False, doc_type, d, verified=True)


CARD_WORDS = re.compile(r"\b(if\s+found|return|property\s+of|valid|signature|signed|student|university|"
                        r"college|school|card|issued|emergency|contact|registrar|holder|bearer|"
                        r"president|dean|address|tel|phone|guardian|parent)\b", re.I)


def _with_debug(result, back_ocr):
    if config.BACK_DEBUG:
        result["text_read"] = [re.sub(r"\d", "#", line) for line in back_ocr["lines"]]
    return result


def _back_check(fields, back_f, back_ocr):
    """confirmed: the back repeats the front's school or ID number (or name).
    card_like: no match, but the text looks like the back of a card.
    unrelated: neither (blank, random photo, unrelated text)."""
    text = "\n".join(back_ocr["lines"])
    nt = norm(text)
    matches = []
    sid = norm(fields["student_id"])
    if sid and len(sid) >= 5 and sid in nt:
        matches.append("student ID number")
    if fields["school"] and (norm(fields["school"]) in nt or
                             (back_f["school"] and similar(fields["school"], back_f["school"]) >= config.TEXT_MATCH_RATIO)):
        matches.append("school name")
    if fields["full_name"] and back_f["full_name"] and similar(fields["full_name"], back_f["full_name"]) >= config.TEXT_MATCH_RATIO:
        matches.append("name")
    if matches:
        return _with_debug({"status": "confirmed", "matched": matches}, back_ocr)
    if len(CARD_WORDS.findall(text)) >= 1 and back_ocr["chars"] >= 10:
        return _with_debug({"status": "card_like", "matched": []}, back_ocr)
    return _with_debug({"status": "unrelated", "matched": []}, back_ocr)


def _compare_sides(front, back):
    """Return (mismatches, minor_differences).
    The ID number is the main check. Name and school text on card backs is often noisy, so a
    difference there only lowers confidence, unless both differ and no matching ID number
    confirms it's the same card."""
    mismatches = []
    ids_match = False
    if front["student_id"] and back["student_id"]:
        ids_match = norm(front["student_id"]) == norm(back["student_id"])
        if not ids_match:
            mismatches.append("student ID number")
    text_diffs = [label for key, label in (("full_name", "name"), ("school", "school name"))
                  if front[key] and back[key] and similar(front[key], back[key]) < config.TEXT_MATCH_RATIO]
    if len(text_diffs) == 2 and not ids_match:
        mismatches += text_diffs
        text_diffs = []
    for key, label in (("academic_year", "academic year"), ("expiration_date", "expiration date")):
        if front[key] and back[key] and front[key] != back[key]:
            mismatches.append(label)
    return mismatches, text_diffs


def _public(f):
    """Fields safe to return: name and ID number are masked unless MASK_PII is off."""
    name, sid = f["full_name"], f["student_id"]
    if config.MASK_PII:
        name = " ".join(w[0] + "*" * (len(w) - 1) for w in name.split()) if name else None
        sid = "*" * max(len(sid) - 3, 0) + sid[-3:] if sid else None
    return {"full_name": name, "student_id": sid, "school": f["school"],
            "academic_year": f["academic_year"],
            "expiration_date": f["expiration_date"].isoformat() if f["expiration_date"] else None}