"""Document type classification: OCR keyword rules + optional CLIP zero-shot (Hugging Face)."""
import re

import config

LABELS = ["Student ID", "Passport", "Driver's License", "Government ID", "Other/Unrecognized Document"]
KEYWORDS = {
    "Student ID": ["student", "university", "college", "school", "campus", "enrol", "matric",
                   "faculty", "academic year", "school year", "undergraduate", "library", "registrar",
                   "student no", "id no", "course", "bachelor", "bs ", "department of", "institute"],
    "Passport": ["passport", "passeport", "pasaporte", "nationality", "place of birth"],
    "Driver's License": ["driver", "driving", "licence", "license", "dl no", "vehicle",
                         "restrictions", "endorsements"],
    # "republic of" and "government" are NOT here: Philippine school cards often print
    # "Republic of the Philippines" or "Government of ..." in their headers.
    "Government ID": ["national id", "identity card", "citizen", "social security",
                      "voter", "national identification", "residence permit", "philsys", "umid"],
}
CLIP_PROMPTS = {
    "Student ID": "a photo of a student ID card from a school or university",
    "Passport": "a photo of a passport page",
    "Driver's License": "a photo of a driver's license",
    "Government ID": "a photo of a national government identity card",
    "Other/Unrecognized Document": "a photo of a receipt, letter, screen or random object",
}
_clip = {"pipe": None, "failed": False}


def _keyword_scores(text):
    t = text.lower()
    hits = {label: sum(k in t for k in kws) for label, kws in KEYWORDS.items()}
    if re.search(r"P<[A-Z<]{3}", text.upper()):     # passport machine-readable zone
        hits["Passport"] += 3
    total = sum(hits.values())
    if total == 0:
        return {label: float(label == LABELS[-1]) for label in LABELS}
    return {label: hits.get(label, 0) / total for label in LABELS}


def _clip_scores(image):
    if not config.USE_CLIP or _clip["failed"]:
        return None
    try:
        if _clip["pipe"] is None:
            from transformers import pipeline
            _clip["pipe"] = pipeline("zero-shot-image-classification", model=config.CLIP_MODEL)
        out = _clip["pipe"](image, candidate_labels=list(CLIP_PROMPTS.values()))
        by_prompt = {o["label"]: o["score"] for o in out}
        return {label: by_prompt[p] for label, p in CLIP_PROMPTS.items()}
    except Exception as e:
        print(f"[classifier] CLIP disabled, using keywords only ({e})")
        _clip["failed"] = True
        return None


def classify(front_image, text):
    """Return (label, score 0-1, all scores). Text rules weigh 60%, CLIP 40%."""
    scores = _keyword_scores(text)
    clip = _clip_scores(front_image)
    if clip:
        scores = {label: 0.6 * scores[label] + 0.4 * clip[label] for label in LABELS}
    label = max(scores, key=scores.get)
    return label, round(scores[label], 3), {k: round(v, 3) for k, v in scores.items()}