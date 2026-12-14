"""OCR wrapper: PaddleOCR (preferred) with a Tesseract fallback.
Returns text lines and confidences; nothing is written to disk."""
import cv2

import config

_engine = None   # (name, instance), loaded once


def _get_engine():
    global _engine
    if _engine:
        return _engine
    if config.OCR_ENGINE in ("auto", "paddle"):
        try:
            from paddleocr import PaddleOCR
            try:    # PaddleOCR 3.x
                # enable_mkldnn=False avoids a PaddlePaddle 3.3 CPU bug
                # ("ConvertPirAttribute2RuntimeAttribute not support ...").
                inst = PaddleOCR(lang="en", use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=True,
                                 enable_mkldnn=False)
            except Exception:   # PaddleOCR 2.x
                inst = PaddleOCR(lang="en", use_angle_cls=True, show_log=False)
            _engine = ("paddleocr", inst)
            return _engine
        except Exception as e:
            if config.OCR_ENGINE == "paddle":
                raise
            print(f"[ocr] PaddleOCR unavailable ({e}); using Tesseract")
    import pytesseract
    pytesseract.get_tesseract_version()   # raises if the tesseract program isn't installed
    _engine = ("tesseract", pytesseract)
    return _engine


def _paddle(inst, img):
    lines = []
    if hasattr(inst, "predict"):            # 3.x API
        for res in inst.predict(img):
            lines += [(t, float(s)) for t, s in zip(res["rec_texts"], res["rec_scores"])]
    else:                                   # 2.x API
        for page in inst.ocr(img, cls=True) or []:
            lines += [(t, float(s)) for _, (t, s) in (page or [])]
    return lines


def _tesseract(pyt, img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] < 1600:                # Tesseract likes larger text
        f = 1600 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    data = pyt.image_to_data(gray, output_type=pyt.Output.DICT)
    grouped = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if word.strip() and conf >= 0:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            grouped.setdefault(key, []).append((word, conf / 100))
    return [(" ".join(w for w, _ in ws), sum(c for _, c in ws) / len(ws)) for ws in grouped.values()]


def run_ocr(bgr):
    name, inst = _get_engine()
    h, w = bgr.shape[:2]
    img = cv2.resize(bgr, (2000, round(h * 2000 / w))) if w > 2000 else bgr
    raw = _paddle(inst, img) if name == "paddleocr" else _tesseract(inst, img)
    lines = [(t.strip(), c) for t, c in raw if t.strip()]
    chars = sum(len(t) for t, _ in lines)
    mean = sum(len(t) * c for t, c in lines) / chars if chars else 0.0
    return {"engine": name, "lines": [t for t, _ in lines], "chars": chars, "mean_conf": round(mean, 3)}