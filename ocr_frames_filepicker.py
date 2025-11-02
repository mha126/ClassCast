import os
import sys
import json
import time
import glob
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from typing import List, Dict, Any

# ---- settings you can tweak ----
LANGS = ["en"]          # add "ar" etc if your board has other languages
MIN_TEXT_LEN = 2        # ignore OCR lines shorter than this many characters
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# ---- light preprocessing for whiteboards/chalkboards ----
def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Contrast Limited Adaptive Histogram Equalization (helps under uneven light)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    # Mild denoise while preserving edges
    den = cv2.fastNlMeansDenoising(enhanced, h=7, templateWindowSize=7, searchWindowSize=21)
    return den

def parse_timestamp_from_name(name: str) -> float:
    # If filenames look like frame_0012_36.00s.jpg -> extract 36.00
    base = os.path.basename(name)
    try:
        parts = base.split("_")
        ts_part = parts[-1]  # e.g., "36.00s.jpg"
        ts = ts_part.replace("s", "")
        ts = os.path.splitext(ts)[0]  # "36.00"
        return float(ts)
    except Exception:
        return -1.0

def pick_directory() -> str:
    root = tk.Tk()
    root.withdraw()
    root.update()
    folder = filedialog.askdirectory(title="Select your frames folder")
    try:
        root.destroy()
    except Exception:
        pass
    return folder or ""

def ocr_folder(frames_dir: str) -> str:
    try:
        import easyocr
    except ImportError:
        raise RuntimeError("EasyOCR is not installed. Run: pip install easyocr")

    if not os.path.isdir(frames_dir):
        raise FileNotFoundError(f"Frames folder not found: {frames_dir}")

    # Collect images
    files: List[str] = []
    for ext in EXTS:
        files.extend(glob.glob(os.path.join(frames_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(frames_dir, f"*{ext.upper()}")))
    files = sorted(set(files))
    if not files:
        raise RuntimeError(f"No images found in {frames_dir}")

    print(f"[INFO] Found {len(files)} images. Initializing OCR reader (langs={LANGS})...")
    t0 = time.time()
    reader = easyocr.Reader(LANGS, gpu=False)   # set gpu=True if you have CUDA set up

    results: List[Dict[str, Any]] = []
    non_empty = 0

    for i, f in enumerate(files, 1):
        img = cv2.imread(f)
        if img is None:
            print(f"[WARN] Could not read image: {f}")
            continue

        pre = preprocess_for_ocr(img)
        # EasyOCR expects RGB; convert preprocessed gray to 3-channel RGB
        rgb = cv2.cvtColor(pre, cv2.COLOR_GRAY2RGB)

        ocr_out = reader.readtext(rgb, detail=1, paragraph=False)
        # ocr_out: list of [bbox, text, conf]

        lines = []
        boxes = []

        for bbox, text, conf in ocr_out:
            text = (text or "").strip()
            if len(text) < MIN_TEXT_LEN:
                continue
            lines.append(text)
            # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]; convert to x1,y1,x2,y2
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            boxes.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])

        joined = " ".join(lines).strip()
        if joined:
            non_empty += 1

        results.append({
            "filename": os.path.basename(f),
            "path": f,
            "timestamp_sec": parse_timestamp_from_name(f),
            "text": joined,
            "boxes": boxes,
            "line_count": len(lines)
        })

        if i % 10 == 0 or i == len(files):
            print(f"[PROGRESS] {i}/{len(files)} processed…")

    out_path = os.path.join(frames_dir, "ocr_results.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)

    dt = time.time() - t0
    print(f"\n✅ OCR complete in {dt:.1f}s.")
    print(f"   Images processed: {len(files)}")
    print(f"   Non-empty OCR results: {non_empty}")
    print(f"   Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    # 1) If a folder was passed on the command line, use it; otherwise open a small folder picker.
    frames_dir = sys.argv[1] if len(sys.argv) > 1 else pick_directory()

    if not frames_dir:
        print("[INFO] No folder selected. Exiting.")
        sys.exit(0)

    try:
        ocr_folder(frames_dir)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
