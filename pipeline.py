import os, sys, json, argparse, subprocess, time, re, math, glob, hashlib
from typing import List, Dict, Any, Optional
import tkinter as tk
from tkinter import filedialog

# ---------------- Settings (tweak here) ----------------
FRAME_INTERVAL_SEC = 10.0
JPEG_QUALITY       = 95
HASH_DIFF_THRESH   = 5
ALIGN_DELTA_SEC    = 5.0
ALIGN_TOPK         = 3
ALIGN_ALPHA_TEXT   = 0.6

# ---------------- Helpers ----------------
def ensure_dir(p: str): os.makedirs(p, exist_ok=True)

def make_project_dirs(video_path: str) -> Dict[str, str]:
    video_dir = os.path.dirname(os.path.abspath(video_path))
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    root = os.path.join(video_dir, f"{video_name}_project")
    dirs = {
        "root": root,
        "frames_raw": os.path.join(root, "frames_raw"),
        "frames_filtered": os.path.join(root, "frames_filtered"),
        "audio": os.path.join(root, "audio"),
        "artifacts": os.path.join(root, "artifacts"),
    }
    for d in dirs.values(): ensure_dir(d)
    return dirs

def extract_audio_ffmpeg(video_path: str, out_wav: str, sr=16000):
    cmd = ["ffmpeg","-y","-i",video_path,"-vn","-ac","1","-ar",str(sr),out_wav]
    print("[Audio]", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("[Audio] Saved:", out_wav)
    except FileNotFoundError:
        print("[Audio][WARN] ffmpeg not found. Install ffmpeg.")
    except subprocess.CalledProcessError as e:
        print("[Audio][WARN] ffmpeg failed:", e.stderr.decode(errors="ignore")[:300])

# ---------------- Frames (OpenCV) ----------------
import cv2
def sample_frames(video_path: str, out_dir: str, step_sec: float) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or total <= 0: raise RuntimeError("Invalid video (fps/frame_count <= 0).")
    print(f"[Frames] FPS={fps:.2f}, total={total}, duration≈{total/fps:.2f}s, step={step_sec}s")

    step = max(1, int(round(fps * step_sec)))
    idx = saved = 0
    meta = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        if idx % step == 0:
            t = idx / fps
            fname = f"frame_{saved:04d}_{t:.2f}s.jpg"
            p = os.path.join(out_dir, fname)
            if cv2.imwrite(p, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                meta.append({"filename": fname, "path": p, "timestamp_sec": float(f"{t:.2f}")})
                saved += 1
        idx += 1
    cap.release()
    print(f"[Frames] Saved {saved} → {out_dir}")
    return meta

# ---------------- Deduplicate (aHash) ----------------
from PIL import Image
def average_hash(image_path: str, hash_size=16) -> int:
    with Image.open(image_path) as im:
        im = im.convert("L").resize((hash_size, hash_size))
        px = list(im.getdata()); avg = sum(px)/len(px)
        bits = "".join("1" if p>avg else "0" for p in px)
        return int(bits, 2)

def hamming(a: int, b: int) -> int: return bin(a ^ b).count("1")

def filter_duplicates(frames_meta: List[Dict[str, Any]], out_dir: str) -> List[Dict[str, Any]]:
    kept = []; last_hash: Optional[int] = None
    for rec in frames_meta:
        h = average_hash(rec["path"])
        if last_hash is None or hamming(h, last_hash) > HASH_DIFF_THRESH:
            src, dst = rec["path"], os.path.join(out_dir, os.path.basename(rec["path"]))
            if src != dst:
                try: os.replace(src, dst)
                except OSError:
                    import shutil; shutil.copy2(src, dst)
            kept.append({"filename": os.path.basename(dst), "path": dst, "timestamp_sec": rec["timestamp_sec"], "hash": h})
            last_hash = h
        # else drop duplicate
    print(f"[Filter] Kept {len(kept)} unique states (from {len(frames_meta)}).")
    return kept

# ---------------- OCR (EasyOCR) ----------------
def run_easyocr_on_frames(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    try:
        import easyocr
    except ImportError:
        raise RuntimeError("EasyOCR missing. Install: pip install easyocr opencv-python-headless pillow")
    reader = easyocr.Reader(["en"], gpu=False)
    results = []
    for i, rec in enumerate(frames, 1):
        img = cv2.imread(rec["path"])
        if img is None: 
            print(f"[OCR][WARN] cannot read {rec['path']}"); 
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(2.0,(8,8)); enhanced = clahe.apply(gray)
        den = cv2.fastNlMeansDenoising(enhanced, h=7, templateWindowSize=7, searchWindowSize=21)
        rgb = cv2.cvtColor(den, cv2.COLOR_GRAY2RGB)

        o = reader.readtext(rgb, detail=1, paragraph=False)
        lines, boxes = [], []
        for bbox, text, conf in o:
            t = (text or "").strip()
            if len(t) < 2: continue
            lines.append(t)
            xs = [int(p[0]) for p in bbox]; ys = [int(p[1]) for p in bbox]
            boxes.append([min(xs), min(ys), max(xs), max(ys)])
        results.append({
            "filename": rec["filename"], "path": rec["path"],
            "timestamp_sec": rec["timestamp_sec"],
            "text": " ".join(lines).strip(),
            "boxes": boxes, "line_count": len(lines)
        })
        if i % 10 == 0 or i == len(frames): print(f"[OCR] {i}/{len(frames)}")
    return results

# ---------------- ASR (use existing transcript.json or whisper CLI) ----------------
def get_or_make_transcript(project_root: str, audio_wav: str) -> Optional[str]:
    out_json = os.path.join(project_root, "artifacts", "transcript.json")
    if os.path.exists(out_json):
        print("[ASR] Using existing transcript:", out_json)
        return out_json
    try:
        print("[ASR] Trying whisper CLI…")
        cmd = ["whisper", audio_wav, "--model","tiny","--task","transcribe","--output_format","json",
               "--output_dir", os.path.dirname(out_json)]
        subprocess.run(cmd, check=True)
        created = os.path.join(os.path.dirname(out_json),
                               os.path.splitext(os.path.basename(audio_wav))[0] + ".json")
        if os.path.exists(created):
            os.replace(created, out_json)
            print("[ASR] Saved:", out_json)
            return out_json
        print("[ASR][WARN] Whisper JSON not found at:", created)
        return None
    except FileNotFoundError:
        print("[ASR][WARN] whisper CLI not found; provide artifacts/transcript.json yourself.")
        return None
    except subprocess.CalledProcessError as e:
        print("[ASR][WARN] whisper failed:", str(e)[:300]); return None

# ---------------- Alignment ----------------
STOPWORDS = set("""the a an and or of to in on at for with from by as is are was were be been being that this those these it its if then else when while do does did done have has had into over under during also so such using""".split())
MATHY_TOKENS = set("""= + - * / ^ _ sum int frac sqrt theta alpha beta gamma delta lambda mu sigma phi psi pi nabla le ge <= >= ~= approx cdot times""".split())
TOKEN_RE = re.compile(r"[A-Za-z0-9_\\^=<>+\-*/\.]+")

def tokenize(text: str) -> List[str]:
    toks = TOKEN_RE.findall((text or "").lower())
    return [t for t in toks if not (t.isalpha() and t in STOPWORDS)]

def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    return 0.0 if not sa or not sb else len(sa & sb)/len(sa | sb)

def mathy_bonus(ta: List[str], tb: List[str]) -> float:
    a = {t for t in ta if (t in MATHY_TOKENS or re.search(r"\d", t))}
    b = {t for t in tb if (t in MATHY_TOKENS or re.search(r"\d", t))}
    inter = len(a & b)
    return 0.0 if inter<=0 else min(0.2, inter*0.05)

def time_score(mid: float, ft: float, delta: float) -> float:
    dist = abs(mid - ft)
    if dist >= delta: return 0.0
    return 0.5 * (1 + math.cos(math.pi * dist / delta))

def align(transcript, ocr, delta_sec=ALIGN_DELTA_SEC, topk=ALIGN_TOPK, alpha_text=ALIGN_ALPHA_TEXT):
    frames = [f for f in ocr if str(f.get("text","")).strip()]
    out, matched = [], 0
    for seg in transcript:
        s = float(seg.get("start",0.0)); e = float(seg.get("end",s))
        mid = 0.5*(s+e); seg_text = seg.get("text","")
        cand = []
        for fr in frames:
            ft = float(fr.get("timestamp_sec",-1.0))
            if ft<0: continue
            if abs(ft-mid) <= delta_sec:
                ta, tb = tokenize(seg_text), tokenize(fr.get("text",""))
                sc = alpha_text*(jaccard(ta,tb)+mathy_bonus(ta,tb)) + (1-alpha_text)*time_score(mid, ft, delta_sec)
                cand.append((sc, fr))
        if not cand and frames:
            nearest = min(frames, key=lambda x: abs(float(x.get("timestamp_sec",1e9))-mid))
            ft = float(nearest.get("timestamp_sec",0.0))
            ta, tb = tokenize(seg_text), tokenize(nearest.get("text",""))
            sc = 0.1*(alpha_text*(jaccard(ta,tb)+mathy_bonus(ta,tb)) + (1-alpha_text)*time_score(mid, ft, delta_sec))
            cand = [(sc, nearest)]
        cand.sort(key=lambda x: x[0], reverse=True)
        top = cand[:topk]
        if top: matched += 1
        out.append({
            "segment": {"start": s, "end": e, "mid": mid, "text": seg_text},
            "matches": [{
                "frame_filename": m[1].get("filename"),
                "frame_time": float(m[1].get("timestamp_sec",-1.0)),
                "frame_text": m[1].get("text",""),
                "score": float(m[0])
            } for m in top],
            "best_score": float(top[0][0]) if top else 0.0
        })
    return out, matched

def write_alignment_report(transcript, ocr_by_name, aligns, frames_dir, out_html):
    def esc(s):
        import html; return html.escape(str(s) if s is not None else "")
    items = []
    for seg, a in zip(transcript, aligns):
        best = (a.get("matches") or [{}])[0]
        fname = best.get("frame_filename",""); imgsrc = os.path.join(frames_dir, fname) if fname else ""
        ocr_text = ocr_by_name.get(fname, {}).get("text","")
        items.append(f"""
        <div class="seg">
          <div><div class="title">[{seg.get('start',0):.2f}–{seg.get('end',0):.2f}s] {esc(seg.get('text',''))}</div>
          <div class="meta">Best score: <b class="score">{a.get('best_score',0.0):.3f}</b></div></div>
          <div class="frame"><img src="{esc(imgsrc)}" alt="{esc(fname)}">
          <div class="meta">{esc(fname)}</div><div class="ocr">{esc(ocr_text)}</div></div>
        </div>""")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
    <style>body{{font-family:Arial;margin:20px}}.seg{{display:grid;grid-template-columns:1fr 360px;gap:16px;margin:16px 0;padding-bottom:16px;border-bottom:1px solid #eee}}.title{{font-size:18px;margin-bottom:6px}}.frame{{border:1px solid #ddd;padding:8px;border-radius:8px}}img{{max-width:340px;height:auto;display:block}}.ocr{{font-size:13px;color:#333;white-space:pre-wrap}}.meta{{color:#666;font-size:12px}}.score{{color:#0a7}}</style>
    </head><body><h1>ClassCast Alignment Report</h1><p class="meta">Segments: {len(transcript)}</p>{''.join(items)}</body></html>"""
    with open(out_html,"w",encoding="utf-8") as f: f.write(html)
    print("[Report] Wrote:", out_html)

# ---------------- File picker ----------------
def pick_video_path() -> str:
    root = tk.Tk(); root.withdraw(); root.update()
    path = filedialog.askopenfilename(
        title="Select lecture video",
        filetypes=[("Video files","*.mp4 *.mov *.avi *.mkv"), ("All files","*.*")]
    )
    try: root.destroy()
    except Exception: pass
    return path or ""

# ---------------- Orchestrator ----------------
def main():
    ap = argparse.ArgumentParser(description="ClassCast one-click pipeline (file picker).")
    ap.add_argument("--interval", type=float, default=FRAME_INTERVAL_SEC, help="Frame interval (sec)")
    args = ap.parse_args()

    video_path = pick_video_path()
    if not video_path:
        print("[INFO] No video selected. Exiting."); sys.exit(0)
    if not os.path.isfile(video_path):
        print("[ERROR] Invalid path."); sys.exit(1)

    dirs = make_project_dirs(video_path)
    print("[Init] Project folder:", dirs["root"])

    audio_wav = os.path.join(dirs["audio"], "audio.wav")
    extract_audio_ffmpeg(video_path, audio_wav)

    raw_meta = sample_frames(video_path, dirs["frames_raw"], step_sec=args.interval)
    json.dump(raw_meta, open(os.path.join(dirs["artifacts"], "frames_raw_meta.json"), "w"), indent=2)

    kept = filter_duplicates(raw_meta, dirs["frames_filtered"])
    json.dump(kept, open(os.path.join(dirs["artifacts"], "frames_filtered_meta.json"), "w"), indent=2)

    ocr_results = run_easyocr_on_frames(kept)
    ocr_json = os.path.join(dirs["artifacts"], "ocr_results.json")
    json.dump(ocr_results, open(ocr_json, "w"), ensure_ascii=False, indent=2)
    print("[OCR] Saved:", ocr_json)

    transcript_json = get_or_make_transcript(dirs["root"], audio_wav)
    if not transcript_json or not os.path.exists(transcript_json):
        print("[ASR][INFO] No transcript; stopping after OCR. Place transcript.json in artifacts/ and rerun.")
        sys.exit(0)

    # Load transcript (supports Whisper JSON or simple list of segments)
    tdata = json.load(open(transcript_json, "r", encoding="utf-8"))
    if isinstance(tdata, dict) and "segments" in tdata:
        transcript = [{"start": s.get("start",0.0), "end": s.get("end",0.0), "text": s.get("text","")} for s in tdata["segments"]]
    elif isinstance(tdata, list) and tdata and isinstance(tdata[0], dict) and "start" in tdata[0]:
        transcript = tdata
    else:
        print("[ASR][ERROR] Unsupported transcript format."); sys.exit(1)

    aligns, matched = align(transcript, ocr_results)
    aligns_json = os.path.join(dirs["artifacts"], "alignments.json")
    json.dump(aligns, open(aligns_json, "w"), ensure_ascii=False, indent=2)
    print(f"[Align] Segments: {len(aligns)}  matched: {matched}")
    print("[Align] Saved:", aligns_json)

    report_html = os.path.join(dirs["artifacts"], "alignment_report.html")
    ocr_by_name = {r["filename"]: r for r in ocr_results}
    write_alignment_report(transcript, ocr_by_name, aligns, dirs["frames_filtered"], report_html)

    print("\n✅ DONE")
    print("Open:", report_html)

if __name__ == "__main__":
    main()
