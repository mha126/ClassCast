import os
import sys
import cv2
import tkinter as tk
from tkinter import filedialog

# ===== settings =====
FRAME_INTERVAL_SECONDS = 3    # change if you want a different sampling interval
JPEG_QUALITY = 95                # 0–100


def extract_frames(video_path: str,
                   frame_interval: float = FRAME_INTERVAL_SECONDS,
                   jpeg_quality: int = JPEG_QUALITY) -> int:
    """Extract frames every `frame_interval` seconds and save as images next to the video."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    outdir = os.path.join(video_dir, f"{video_name}_frames")
    os.makedirs(outdir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (total_frames / fps) if fps else 0.0

    if not fps or total_frames == 0:
        cap.release()
        raise RuntimeError("Invalid or empty video file (fps/frame_count is zero).")

    print(f"[INFO] Opened: {video_path}")
    print(f"[INFO] FPS={fps:.2f}, total_frames={total_frames}, duration≈{duration:.2f}s")
    print(f"[INFO] Sampling every {frame_interval:.2f}s")
    print(f"[INFO] Output dir: {outdir}")

    step = max(1, int(round(fps * frame_interval)))
    idx, saved = 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            t_sec = idx / fps
            fname = os.path.join(outdir, f"frame_{saved:04d}_{t_sec:.2f}s.jpg")
            ok = cv2.imwrite(fname, frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            if ok:
                print(f"[SAVE] {fname}")
                saved += 1
            else:
                print(f"[WARN] Failed to write: {fname}")
        idx += 1

    cap.release()
    print(f"\n✅ Done! {saved} frames saved to: {outdir}")
    return saved


def pick_video_path() -> str:
    """Open a file picker without showing a main window; return selected path or ''."""
    root = tk.Tk()
    root.withdraw()                 # hide the main window
    root.update()
    path = filedialog.askopenfilename(
        title="Select a lecture video",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")]
    )
    try:
        root.destroy()
    except Exception:
        pass
    return path or ""


if __name__ == "__main__":
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = pick_video_path()

    if not video_path:
        print("[INFO] No video selected. Exiting.")
        sys.exit(0)

    try:
        frame_count = extract_frames(video_path, FRAME_INTERVAL_SECONDS, JPEG_QUALITY)
        print(f"\n🎉 The video produced {frame_count} captured frames.")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
