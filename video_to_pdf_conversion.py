import cv2
import os
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image

def extract_frames_to_pdf(video_path, frame_interval=60):
    """
    Extracts frames from a video every 'frame_interval' seconds,
    directly creates a PDF (without keeping the image files).
    """
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_pdf_path = os.path.join(video_dir, f"{video_name}_frames.pdf")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("Error", f"❌ Could not open video:\n{video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (total / fps) if fps else 0
    print(f"🎬 Video opened: {video_path}")
    print(f"Duration ≈ {duration:.2f}s, FPS={fps:.2f}")

    step = max(1, int(round(fps * frame_interval)))
    idx, saved = 0, 0
    frames = []  # will store PIL images in memory

    temp_dir = tempfile.mkdtemp()  # temporary folder (auto deleted)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            # Convert OpenCV (BGR) to RGB for Pillow
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_path = os.path.join(temp_dir, f"frame_{saved:04d}.jpg")
            cv2.imwrite(frame_path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            img = Image.open(frame_path).convert("RGB")
            frames.append(img)
            saved += 1
        idx += 1

    cap.release()

    if not frames:
        messagebox.showerror("Error", "❌ No frames extracted.")
        return

    # Create a single PDF directly
    frames[0].save(output_pdf_path, save_all=True, append_images=frames[1:])
    print(f"✅ PDF created: {output_pdf_path}")
    messagebox.showinfo("Success", f"✅ PDF created successfully:\n{output_pdf_path}")

    # Cleanup temporary image files
    for f in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, f))
    os.rmdir(temp_dir)


def run_extraction_to_pdf():
    root = tk.Tk()
    root.withdraw()

    video_path = filedialog.askopenfilename(
        title="Select a lecture video",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv")]
    )

    if not video_path:
        print("❌ No video selected.")
        return

    extract_frames_to_pdf(video_path, frame_interval=2)


if __name__ == "__main__":
    run_extraction_to_pdf()
