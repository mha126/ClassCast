import cv2
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

# --- Function to extract frames ---
def extract_frames(video_path, frame_interval=3):
    """
    Extract frames from the given video file every 'frame_interval' seconds.
    Saves them in a folder next to the video and shows progress in console.
    """
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(video_dir, f"{video_name}_frames")
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("Error", "❌ Could not open the selected video.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (total / fps) if fps else 0
    print(f"Opened: {video_path}")
    print(f"FPS={fps:.2f}, total_frames={total}, duration≈{duration:.2f}s")

    if not fps or total == 0:
        messagebox.showerror("Error", "❌ Invalid or empty video file.")
        return None

    step = max(1, int(round(fps * frame_interval)))
    idx, saved = 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            t = round(idx / fps, 2)
            fname = os.path.join(output_dir, f"frame_{saved:04d}_{t:.2f}s.jpg")
            if cv2.imwrite(fname, frame):
                print(f"💾 {fname}")
                saved += 1
        idx += 1

    cap.release()
    messagebox.showinfo("Success", f"✅ Done! {saved} frames saved to:\n{output_dir}")
    return output_dir  # <-- NEW: returns folder path for use by other functions


# --- Function to open file dialog (GUI handler) ---
def upload_video():
    file_path = filedialog.askopenfilename(
        title="Select a video",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv")]
    )
    if not file_path:
        return
    print(f"You selected: {file_path}")
    extract_frames(file_path)


# --- Run GUI only when this file is executed directly ---
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Frame Extractor")
    root.geometry("400x200")

    label = tk.Label(root, text="🎥 Extract Frames from a Video", font=("Arial", 14))
    label.pack(pady=20)

    upload_button = tk.Button(root, text="Upload Video", font=("Arial", 12), command=upload_video)
    upload_button.pack(pady=10)

    exit_button = tk.Button(root, text="Exit", font=("Arial", 10), command=root.destroy)
    exit_button.pack(pady=10)

    root.mainloop()
