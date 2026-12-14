"""Configuration. Edit values here or override them with environment variables."""
import os


def _flag(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


# The academic year a valid ID must belong to, format "YYYY-YYYY".
CURRENT_ACADEMIC_YEAR = os.getenv("CURRENT_ACADEMIC_YEAR", "2026-2027")

# What "verified" means:
#   "id_document": verified=true when every ID document check passes. No school records needed.
#                  This shows the ID looks genuine and current; it does not prove enrollment.
#   "registrar":   also requires confirmation from school records (ENROLLMENT_CSV or your SIS API).
VERIFICATION_POLICY = os.getenv("VERIFICATION_POLICY", "id_document")

OCR_ENGINE = os.getenv("OCR_ENGINE", "auto")        # auto | paddle | tesseract
USE_CLIP = _flag("USE_CLIP", "1")                    # visual zero-shot classifier
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

# What to do when the back of the card doesn't confirm the front:
#   "review":     (stricter, opt-in) back unrelated to the front (no card-like text, nothing matching) -> manual review;
#                 back looks like a card but no field matches -> pass with lower confidence.
#   "confidence": never block, only lower the confidence.
#   "off":        no back check beyond the existing ID-number comparison.
BACK_CHECK = os.getenv("BACK_CHECK", "confidence").strip().lower()
# Local testing only: add the text read from the back (digits masked) to details.back_check.
BACK_DEBUG = _flag("BACK_DEBUG", "0")

# Per-school ID numbering rules (e.g. first 2 digits = entry year). Used only for cards with no date.
# Set USE_ID_PREFIX_RULES=0 to send undated cards to manual review instead.
USE_ID_PREFIX_RULES = _flag("USE_ID_PREFIX_RULES", "1")

# Fallback for undated cards at schools with no rule: read a year from the start of the ID number
# (2025123456, 2021-00123-MN-0 or 25-10659-470 -> 2025/2021/2025). Only counts if it is a plausible recent year.
USE_ID_YEAR_GUESS = _flag("USE_ID_YEAR_GUESS", "1")
ID_YEAR_GUESS_MAX_YEARS = int(os.getenv("ID_YEAR_GUESS_MAX_YEARS", "5"))   # years after that year still treated as current
SCHOOL_RULES_FILE = os.getenv("SCHOOL_RULES_FILE", os.path.join(os.path.dirname(__file__), "data", "school_rules.json"))

# Registrar export, used only when VERIFICATION_POLICY="registrar"
# (CSV columns: student_id,full_name,academic_year,status).
ENROLLMENT_CSV = os.getenv("ENROLLMENT_CSV", "").strip() or None

INCLUDE_DETAILS = _flag("INCLUDE_DETAILS", "1")     # add per-check details to the JSON
MASK_PII = _flag("MASK_PII", "1")                   # mask name and ID number in details
DATE_DAYFIRST = _flag("DATE_DAYFIRST", "0")         # read 05/06/2027 as 5 June if true

# --- Thresholds: calibrate on genuine IDs from your own institution ---
MIN_SIDE_PX = 500           # smallest acceptable image side, pixels
MIN_SHARPNESS = 50.0        # Laplacian variance at 1000 px width (lower = blurrier)
MIN_BRIGHTNESS, MAX_BRIGHTNESS = 40, 235
MAX_GLARE_RATIO = 0.12      # share of blown-out pixels
MIN_OCR_CHARS = 25          # characters that must be read on the front
MIN_OCR_CONF = 0.55         # mean OCR confidence, 0-1
CLASSIFY_ACCEPT = 0.55      # minimum "Student ID" score to continue
CLASSIFY_REJECT = 0.60      # minimum score of another type to auto-reject
ELA_RATIO_MAX = 12.0        # error-level-analysis hotspot ratio
COPY_MOVE_MAX = 30          # matching keypoints that share one shift
TEXT_MATCH_RATIO = 0.80     # fuzzy match for names and school names
EDITING_SOFTWARE = ("photoshop", "gimp", "affinity", "pixelmator", "canva",
                    "paint.net", "snapseed", "picsart", "lightroom", "facetune")