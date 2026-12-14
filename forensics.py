"""Image loading, quality checks and tampering heuristics (OpenCV + Pillow).
These are screening signals, not proof: flagged images go to a human reviewer."""
import io
import math
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

import config

try:  # iPhone photos are often HEIC; this lets Pillow open them
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def load_image(source):
    """Accepts a file path or in-memory bytes (BytesIO).
    Returns (upright BGR array, original PIL image with its metadata). Nothing is saved."""
    pil = Image.open(source)
    pil.load()
    upright = ImageOps.exif_transpose(pil).convert("RGB")
    return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR), pil


def _resize(bgr, width=1000):
    h, w = bgr.shape[:2]
    return cv2.resize(bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def quality_check(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(_resize(bgr), cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    glare = float((gray >= 253).mean())
    issues = []
    if min(h, w) < config.MIN_SIDE_PX:
        issues.append(f"resolution too low ({w}x{h})")
    if sharpness < config.MIN_SHARPNESS:
        issues.append("blurry")
    if not config.MIN_BRIGHTNESS <= brightness <= config.MAX_BRIGHTNESS:
        issues.append("too dark or overexposed")
    if glare > config.MAX_GLARE_RATIO:
        issues.append("strong glare")
    return {"ok": not issues, "issues": issues, "size": f"{w}x{h}", "sharpness": round(sharpness, 1),
            "brightness": round(brightness, 1), "glare_ratio": round(glare, 3)}


def near_duplicate(a, b):
    """True if front and back are (almost) the same picture."""
    def tiny(x):
        return cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (64, 40),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(tiny(a) - tiny(b)).mean()) < 3.0


def _software_tag(pil):
    try:
        tag = pil.getexif().get(0x0131)   # EXIF "Software" field
    except Exception:
        tag = None
    tag = tag or pil.info.get("Software") or pil.info.get("software")
    return str(tag).strip() if tag else None


def ela_ratio(pil):
    """Error Level Analysis: re-save as JPEG and compare. Locally edited regions often
    recompress differently from the rest. Returns hotspot/median ratio, JPEG only."""
    if (pil.format or "").upper() not in ("JPEG", "MPO"):
        return None
    rgb = pil.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=90)
    resaved = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    diff = np.abs(np.asarray(rgb, np.int16) - np.asarray(resaved, np.int16)).max(axis=2)
    b = 32
    h, w = diff.shape[0] // b * b, diff.shape[1] // b * b
    blocks = diff[:h, :w].astype(np.float32).reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    return round(float(np.percentile(blocks, 99.5)) / (float(np.median(blocks)) + 1.0), 2)


def copy_move_score(bgr):
    """Size of the largest group of near-identical keypoint pairs sharing one shift.
    A pasted region (e.g. a copied digit or photo) produces many matches with the same offset."""
    gray = cv2.cvtColor(_resize(bgr), cv2.COLOR_BGR2GRAY)
    kps, des = cv2.ORB_create(nfeatures=3000).detectAndCompute(gray, None)
    if des is None or len(kps) < 10:
        return 0
    offsets = Counter()
    for matches in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, des, k=3):
        for m in matches[1:]:                       # matches[0] is the keypoint itself
            (x1, y1), (x2, y2) = kps[m.queryIdx].pt, kps[m.trainIdx].pt
            dx, dy = x2 - x1, y2 - y1
            if m.distance < 20 and math.hypot(dx, dy) > 40:
                if dx < 0 or (dx == 0 and dy < 0):
                    dx, dy = -dx, -dy
                offsets[(round(dx / 8), round(dy / 8))] += 1
    return max(offsets.values()) // 2 if offsets else 0


def forensics_check(bgr, pil):
    software = _software_tag(pil)
    edited = bool(software) and any(s in software.lower() for s in config.EDITING_SOFTWARE)
    ela = ela_ratio(pil)
    copy_move = copy_move_score(bgr)
    flags = []
    if ela is not None and ela > config.ELA_RATIO_MAX:
        flags.append("uneven compression, possible local edits")
    if copy_move >= config.COPY_MOVE_MAX:
        flags.append("duplicated regions, possible copy-paste")
    return {"software_tag": software, "editing_software_detected": edited,
            "ela_ratio": ela, "copy_move_score": copy_move, "flags": flags}
