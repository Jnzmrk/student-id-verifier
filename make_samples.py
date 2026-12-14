"""Generate synthetic (fake) card images in ./samples to try the pipeline. Not real documents."""
from pathlib import Path

import cv2
import numpy as np

import config
from extractor import parse_academic_year

OUT = Path("samples")
START, END = parse_academic_year(config.CURRENT_ACADEMIC_YEAR)
FONT = cv2.FONT_HERSHEY_DUPLEX


def card(path, header, lines, seed, photo=False, barcode=False):
    rng = np.random.default_rng(seed)
    img = np.full((640, 1010, 3), (215, 225, 235), np.uint8)
    cv2.rectangle(img, (0, 0), (1010, 110), (110, 60, 25), -1)
    cv2.putText(img, header, (30, 72), FONT, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    x = 40
    if photo:
        cv2.rectangle(img, (40, 150), (250, 420), (160, 150, 140), -1)
        cv2.circle(img, (145, 250), 60, (120, 110, 100), -1)
        x = 290
    for i, text in enumerate(lines):
        cv2.putText(img, text, (x, 180 + i * 62), FONT, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
    if barcode:
        for bx in range(60, 600, 6):
            if rng.random() > 0.45:
                cv2.rectangle(img, (bx, 520), (bx + int(rng.integers(2, 5)), 600), (20, 20, 20), -1)
    img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    cv2.imwrite(str(OUT / path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    uni = "NORTHFIELD STATE UNIVERSITY"
    card("valid_front.jpg", uni, ["STUDENT ID CARD", "Name: Jane Doe", f"Student No: {START}001234",
         f"Academic Year: {START}-{END}", f"Valid until: 30 Jun {END}"], 1, photo=True)
    card("valid_back.jpg", uni, [f"Student No: {START}001234", "This card is property of the",
         "university. If found, return to the", "Registrar Office."], 2, barcode=True)
    card("outdated_front.jpg", uni, ["STUDENT ID CARD", "Name: John Smith", f"Student No: {START - 1}009876",
         f"Academic Year: {START - 1}-{END - 1}"], 3, photo=True)
    card("outdated_back.jpg", uni, [f"Student No: {START - 1}009876", "If found, return to the",
         "Registrar Office."], 4, barcode=True)
    card("passport_front.jpg", "PASSPORT", ["Type P   Code UTO", "Surname: DOE", "Given names: JANE",
         "Nationality: UTOPIAN", "P<UTODOE<<JANE<<<<<<<<<<<<<<<<<<"], 5, photo=True)
    card("passport_back.jpg", "OBSERVATIONS", ["This passport remains the property",
         "of the issuing government."], 6)
    print(f"Synthetic samples written to {OUT.resolve()}")
