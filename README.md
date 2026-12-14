# Student ID verification: open-source MVP

A local prototype that checks the front and back of a student ID and returns a JSON verdict.
It uses only open-source models and no paid APIs. After the first model download it runs fully offline.

> **What "verified" means (`VERIFICATION_POLICY`):**
> - `id_document` (default): `verified: true` when every ID document check passes (document type,
>   quality, tampering screening, completeness, front/back consistency, current academic year,
>   not expired). This shows the ID looks genuine and current. It does **not** prove the person
>   is enrolled today, and it can't detect someone using another student's real card.
> - `registrar`: also requires school records to confirm active enrollment; otherwise the result
>   is `UNVERIFIED_STUDENT_STATUS`.

## 1. Recommended technologies

| Component | Role here | Local deployment | Hardware | License | Limitations |
|---|---|---|---|---|---|
| **PaddleOCR 3.x** (recommended OCR) | Reads text from photos of cards | `pip install paddlepaddle paddleocr`; models (~20–100 MB) download on first run | CPU ok, ~1–3 s/image; GPU optional | Apache-2.0 | Heavy dependency, API changes between versions |
| **Tesseract 5** (fallback OCR) | Same, lighter | System package + `pytesseract` | Any CPU, <200 MB RAM | Apache-2.0 | Weak on glare, curved or low-contrast photos |
| **OpenCV + Pillow** | Quality gate (blur, light, glare), EXIF check, error-level analysis, copy-move detection | `pip` only | Any CPU | Apache-2.0 / MIT-CMU | Heuristics: screen for review, never prove forgery |
| **CLIP ViT-B/32** via Hugging Face Transformers | Zero-shot visual document type (student ID, passport, licence, gov ID, other) | Downloads ~600 MB once, then offline (`HF_HUB_OFFLINE=1`) | CPU ok (~0.3–1 s), 8 GB RAM recommended | MIT (model), Apache-2.0 (Transformers) | Not trained on IDs; fine-tune on your own labelled cards for production |
| **Gradio** | Local upload UI | `pip` | Any | Apache-2.0 | Prototype UI, not hardened for public internet |

**Other open-source options for later:** Donut (MIT) for layout-aware field extraction;
fine-tuning a small ViT/EfficientNet classifier on your own ID dataset; pyzbar/OpenCV to
decode barcodes and compare them with the printed ID number. Avoid LayoutLMv3 for commercial
use (CC BY-NC-SA). Research forgery models such as TruFor are often non-commercial, so check licenses.

**Minimum machine:** 4-core CPU, 8 GB RAM, ~3 GB disk. A typical check takes 2–8 s on CPU.

## 2. Architecture

```
 React Native app ──HTTPS──▶ your backend (auth, rate limits)
                                   │ private network + API_KEY
                                   ▼
                     api.py  POST /v1/verify      (also: Gradio app.py, cli.py for testing)
                       ▼
               verifier.py  — pipeline + decision logic
   ├─ forensics.py   quality gate, duplicate check, EXIF, ELA, copy-move  (OpenCV/Pillow)
   ├─ ocr.py         PaddleOCR → Tesseract fallback
   ├─ classifier.py  OCR keyword rules (60%) + CLIP zero-shot (40%)
   ├─ extractor.py   name, ID number, school, academic year, expiry (rules/regex)
   └─ enrollment.py  registrar lookup, only with VERIFICATION_POLICY=registrar
                       ▼
                 JSON result
```

## 3. Workflow and decision logic

Checks run in this order and the **first failure decides** the outcome:

| # | Check | Outcome on failure | Manual review |
|---|---|---|---|
| 0 | Both images present and openable | `INVALID_OR_UNREADABLE_IMAGE` | no (resubmit) |
| 1 | Resolution, sharpness, lighting, glare; front ≠ back | `INVALID_OR_UNREADABLE_IMAGE` | no |
| 2 | Enough text read with good OCR confidence | `INVALID_OR_UNREADABLE_IMAGE` | no |
| 3 | Document is a student ID | `INVALID_DOCUMENT_TYPE` (confident) / `MANUAL_REVIEW_REQUIRED` (unsure) | no / yes |
| 4a | No editing software in metadata | `TAMPERED_DOCUMENT` | yes |
| 4b | No ELA hotspots or duplicated regions | `POSSIBLE_FORGERY` | yes |
| 5 | Name, ID number, school readable | `INVALID_OR_UNREADABLE_IMAGE` (2+ missing) / `MANUAL_REVIEW_REQUIRED` (1 missing) | no / yes |
| 6 | Front and back agree: ID number, year and expiry must match. A name or school difference alone only lowers confidence (card backs are noisy); both differing with no matching ID number is a mismatch. Emergency-contact sections and notices like "If found, return to…" are ignored | `INCONSISTENT_ID_INFORMATION` | yes |
| 7 | Not expired; academic year = configured current year | `EXPIRED_ID` / `OUTDATED_STUDENT_ID`; missing or future year → `MANUAL_REVIEW_REQUIRED` | no / yes |
| 8 | *Only with `VERIFICATION_POLICY=registrar`:* school records confirm active enrollment and name | `UNVERIFIED_STUDENT_STATUS` (no DB, not found, inactive) / `INCONSISTENT_ID_INFORMATION` (name differs) | yes |
| ✓ | Everything passes (steps 0–7, plus 8 if enabled) | `VALID_STUDENT_ID`, `verified: true` | no |

**Confidence score (0–100)** is confidence in *this assessment*, not authenticity. Hard facts
(missing image, editing software in metadata) score high. Results that depend on OCR and
classification are scored from OCR confidence (60%) and classification confidence (40%).
Heuristic flags such as `POSSIBLE_FORGERY` score low on purpose.

## 4. Install and run

```bash
cd student-id-verifier
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# OCR engine: choose one (or both; PaddleOCR is used first when present)
pip install paddlepaddle paddleocr                  # A) recommended
# B) Tesseract: macOS `brew install tesseract` · Ubuntu `sudo apt install tesseract-ocr`
#    Windows: install from github.com/UB-Mannheim/tesseract/wiki and add it to PATH

python make_samples.py             # creates synthetic test cards in ./samples
python app.py                      # open http://127.0.0.1:7860
python cli.py samples/valid_front.jpg samples/valid_back.jpg
uvicorn api:app --port 8000      # REST API for the mobile app (Python 3.10+)
```

Expected results with the synthetic samples (they're clean renders, so OCR should read them):
`valid_*` → `VALID_STUDENT_ID`, `outdated_*` → `OUTDATED_STUDENT_ID`, `passport_*` → `INVALID_DOCUMENT_TYPE`.

**Configuration** lives in `config.py`; every setting can also be set as an environment variable:

```bash
CURRENT_ACADEMIC_YEAR=2027-2028 python app.py
VERIFICATION_POLICY=registrar ENROLLMENT_CSV=data/registrar_sample.csv python app.py   # require school records
USE_CLIP=0 OCR_ENGINE=tesseract python app.py            # lightest setup
HF_HUB_OFFLINE=1 python app.py                           # fully offline after first run
```

## 5. Example output

```json
{
  "verified": false,
  "confidence_score": 91,
  "document_type": "Student ID",
  "reason_classification": "OUTDATED_STUDENT_ID",
  "reason": "The ID belongs to academic year 2025-2026, not the current academic year 2026-2027.",
  "requires_manual_review": false,
  "details": { "image_quality": {...}, "ocr": {...}, "classification": {...},
               "forensics": {...}, "extracted_fields": {"full_name": "J*** S****", "student_id": "*******876", ...} }
}
```
Set `INCLUDE_DETAILS=0` to return only the six required fields.

## Mobile integration (React Native)

**Where the models run:** on your server, not on the phone. PaddleOCR, CLIP and the forensic
checks need hundreds of MB and the original image bytes, and verification logic on a device can
be tampered with. The app only captures the photos and shows the result.

**Run the API:**

```bash
API_KEY=change-me uvicorn api:app --host 0.0.0.0 --port 8000
# ENABLE_DOCS=1 adds interactive docs at /docs during development
```

`POST /v1/verify` takes `multipart/form-data` with the fields `front` and `back`. It always
returns the JSON schema above, including for a missing side. HTTP errors are only used for a
bad API key (401) or an oversized file (413).

**Recommended topology:** don't call this service straight from the app. An API key shipped
inside a mobile app can be extracted. Have the app upload to your existing backend, which
checks the user's session, rate-limits, and forwards to this service over a private network
with `X-API-Key`. Serve everything over HTTPS.

**Capture in the app:**

- Use the camera, not the photo library, so users can't upload edited or downloaded images.
- Upload the original photo. Don't crop it in the picker (`allowsEditing: false`), resize it, or
  lower the quality. Re-compression and stripped metadata weaken the tampering checks.
- HEIC photos from iPhones are accepted (`pillow-heif`).
- Show a card-shaped overlay and tips (flat surface, no glare, fill the frame). Most rejections
  are image quality problems.
- A check takes 2–8 s, so show a progress state and set the request timeout to about 30 s.
- Delete local copies of the photos after upload, and don't save them to the camera roll.

**Client example (Expo / React Native, TypeScript):**

```ts
import * as ImagePicker from 'expo-image-picker';

export type VerificationResult = {
  verified: boolean;
  confidence_score: number;
  document_type: string;
  reason_classification: string;
  reason: string;
  requires_manual_review: boolean;
};

export async function captureSide(): Promise<string | null> {
  const res = await ImagePicker.launchCameraAsync({ quality: 1, allowsEditing: false });
  return res.canceled ? null : res.assets[0].uri;
}

// Calls YOUR backend, which forwards to /v1/verify with the API key.
export async function verifyStudentId(frontUri: string, backUri: string, token: string) {
  const form = new FormData();
  form.append('front', { uri: frontUri, name: 'front.jpg', type: 'image/jpeg' } as any);
  form.append('back', { uri: backUri, name: 'back.jpg', type: 'image/jpeg' } as any);
  const res = await fetch('https://api.example.com/student-id/verify', {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },   // don't set Content-Type: fetch adds the boundary
    body: form,
  });
  if (!res.ok) throw new Error(`Verification request failed (${res.status})`);
  return (await res.json()) as VerificationResult;
}
```

Drive the app's UI from `reason_classification`. For example, `INVALID_OR_UNREADABLE_IMAGE`
prompts a retake, `requires_manual_review` shows "under review", and `VALID_STUDENT_ID` unlocks
the feature. Hide `details` from end users, or turn it off with `INCLUDE_DETAILS=0`.

**Scaling:** each uvicorn worker loads its own models (~1.5–2 GB RAM with CLIP and PaddleOCR),
and requests are processed one at a time per worker. Add workers or containers to handle more load.

## Privacy

- The Gradio test UI runs on `127.0.0.1` only. The API reads uploads into memory and never writes them to disk.
- Don't log request bodies in your backend or reverse proxy.
- Images are processed in memory and never saved by the app. Gradio's temporary upload
  copies are purged automatically (`delete_cache`).
- Raw OCR text is never returned. Name and ID number are masked in `details` (`MASK_PII=1`).
- Keep registrar CSVs out of version control and restrict file permissions.

## Known limitations and next steps

- Field extraction is rule-based. Layouts vary by school, so add your institution's labels to
  `extractor.py` or move to a fine-tuned extractor (Donut).
- Forensic thresholds (`ELA_RATIO_MAX`, `COPY_MOVE_MAX`) must be calibrated on genuine IDs.
  Expect false positives on cards with repeating patterns and false negatives on skilled forgeries.
- No liveness or photo-of-screen detection, face matching, or barcode/hologram checks yet.

## Per-school ID number rules (undated cards)

Many cards show no academic year or expiry date. Some schools put the entry year in the ID number
(for example New Era University: `25-10659-470` means the student started in 2025). Add such schools to
`data/school_rules.json`:

```json
{ "name": "New Era University", "aliases": ["new era university"], "id_year_prefix_digits": 2, "max_years": 5 }
```

- Used only when the card has no academic year or expiry date. A printed date always wins.
- `aliases` are matched against the text read from the card. Add the spellings the school prints.
- `max_years`: how many years after entry a card still counts as current. Older entries go to manual review.
- This proves when the student **started**, not that they are still enrolled, so the confidence score is lowered
  and the reason says so. A student who dropped out recently would still pass.
- Turn it off with `USE_ID_PREFIX_RULES=0`. Undated cards then go to manual review.

## Saving verified students (discount abuse protection)

When your backend sends `account_id` with the images and the ID passes, the service saves a small record
(`store.py`, SQLite at `data/verified_students.db`):

| Stored | Not stored |
|---|---|
| name, school, academic year (or entry year from the ID number), the year it's valid for, verification time, a keyed hash of the ID number | the photos, the raw ID number |

```bash
ID_HASH_PEPPER=<long random secret> API_KEY=<key> uvicorn api:app --port 8000
```

`ID_HASH_PEPPER` turns storage on. Keep it secret and never change it, or old records stop matching. Without it
nothing is saved and a warning prints at startup.

- **One ID, one account per year.** A second account sending the same ID number from the same school gets
  `DUPLICATE_ID_USE` (verified false, manual review). The other account's id is never revealed.
- **Re-verifying the same account** just refreshes its record.
- **Discount check:** `GET /v1/students/{account_id}` returns `{"eligible": true, ...}` or
  `{"eligible": false, "reason": "NOT_VERIFIED" | "REVERIFY_REQUIRED"}`. Eligibility only lasts for the academic year set in
  `CURRENT_ACADEMIC_YEAR`, so students re-verify each year.
- **Deletion:** `DELETE /v1/students/{account_id}` removes a record. Call it when a user deletes their account.
- **Retention:** records older than `RECORD_RETENTION_DAYS` (default 730) are purged at startup.
- Put the database file on an encrypted disk with restricted access, and mention name/school storage in your privacy policy.
