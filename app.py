import streamlit as st
import cv2
import tempfile
import os
import time
import json
import numpy as np
from PIL import Image
from pathlib import Path
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# OCR engine abstractions
# ---------------------------------------------------------------------------

@dataclass
class OCRResult:
    frame_number: int
    timestamp_sec: float
    text: str


class OCREngine(ABC):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(self, image: np.ndarray) -> str: ...


class TesseractEngine(OCREngine):
    def __init__(self):
        import pytesseract
        self._pytesseract = pytesseract

    def name(self) -> str:
        return "Tesseract"

    def run(self, image: np.ndarray) -> str:
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return self._pytesseract.image_to_string(pil_img).strip()


class EasyOCREngine(OCREngine):
    def __init__(self, languages: Optional[List[str]] = None):
        import easyocr
        self._reader = easyocr.Reader(languages or ["en"], gpu=False)

    def name(self) -> str:
        return "EasyOCR"

    def run(self, image: np.ndarray) -> str:
        results = self._reader.readtext(image)
        return "\n".join(entry[1] for entry in results).strip()


class PaddleOCREngine(OCREngine):
    def __init__(self, lang: str = "en"):
        from paddleocr import PaddleOCR
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def name(self) -> str:
        return "PaddleOCR"

    def run(self, image: np.ndarray) -> str:
        result = self._ocr.ocr(image, cls=True)
        lines: List[str] = []
        if result and result[0]:
            for line in result[0]:
                lines.append(line[1][0])
        return "\n".join(lines).strip()


ENGINE_OPTIONS: Dict[str, type] = {
    "Tesseract": TesseractEngine,
    "EasyOCR": EasyOCREngine,
    "PaddleOCR": PaddleOCREngine,
}

# ---------------------------------------------------------------------------
# Frame extraction helpers
# ---------------------------------------------------------------------------

def extract_frames(video_path: str, every_n: int = 30):
    """Yield (frame_number, timestamp_sec, frame_bgr) from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % every_n == 0:
            yield frame_idx, frame_idx / fps, frame
        frame_idx += 1

    cap.release()


def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_sec"] = info["frame_count"] / info["fps"] if info["fps"] else 0
    cap.release()
    return info


def format_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Video OCR", page_icon="🔍", layout="wide")

    st.title("Video OCR")
    st.markdown("Extract text from video frames using your choice of OCR engine.")

    # --- Sidebar controls ---
    with st.sidebar:
        st.header("Settings")

        engine_name = st.selectbox(
            "OCR Engine",
            list(ENGINE_OPTIONS.keys()),
            help="Choose which OCR model to use for text extraction.",
        )

        frame_interval = st.slider(
            "Process every Nth frame",
            min_value=1,
            max_value=300,
            value=30,
            step=1,
            help="Higher values = faster processing but may miss text. 30 ≈ one frame per second at 30 fps.",
        )

        deduplicate = st.checkbox(
            "De-duplicate consecutive identical text",
            value=True,
            help="Skip results where the extracted text is the same as the previous frame.",
        )

        min_text_length = st.number_input(
            "Minimum text length",
            min_value=0,
            max_value=500,
            value=1,
            help="Ignore frames where the detected text is shorter than this.",
        )

    # --- Video input ---
    input_mode = st.radio(
        "Video source",
        ["Upload a file", "Enter a local path"],
        horizontal=True,
    )

    video_path: Optional[str] = None

    if input_mode == "Upload a file":
        uploaded = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.read())
            tmp.flush()
            video_path = tmp.name
    else:
        path_input = st.text_input("Absolute path to video file")
        if path_input and os.path.isfile(path_input):
            video_path = path_input
        elif path_input:
            st.error("File not found. Please check the path.")

    if video_path is None:
        st.info("Provide a video to get started.")
        return

    # --- Video preview & info ---
    info = get_video_info(video_path)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Duration", f"{info['duration_sec']:.1f}s")
    col2.metric("FPS", f"{info['fps']:.1f}")
    col3.metric("Resolution", f"{info['width']}×{info['height']}")
    frames_to_process = info["frame_count"] // frame_interval
    col4.metric("Frames to process", str(frames_to_process))

    st.video(video_path)

    # --- Run OCR ---
    if st.button("Run OCR", type="primary", use_container_width=True):
        with st.status(f"Initialising {engine_name}...", expanded=True) as status:
            try:
                engine = ENGINE_OPTIONS[engine_name]()
            except Exception as e:
                st.error(f"Failed to load **{engine_name}**: {e}")
                return

            status.update(label="Processing frames...", state="running")
            progress = st.progress(0.0)
            results: list[OCRResult] = []
            prev_text = ""
            processed = 0

            for frame_no, ts, frame in extract_frames(video_path, frame_interval):
                text = engine.run(frame)

                if len(text) < min_text_length:
                    processed += 1
                    progress.progress(min(processed / max(frames_to_process, 1), 1.0))
                    continue

                if deduplicate and text == prev_text:
                    processed += 1
                    progress.progress(min(processed / max(frames_to_process, 1), 1.0))
                    continue

                results.append(OCRResult(frame_no, ts, text))
                prev_text = text
                processed += 1
                progress.progress(min(processed / max(frames_to_process, 1), 1.0))

            progress.progress(1.0)
            status.update(label="Done!", state="complete")

        st.success(f"Extracted text from **{len(results)}** frames.")

        if not results:
            st.warning("No text was detected in any of the sampled frames.")
            return

        # --- Display results ---
        st.subheader("Results")

        for r in results:
            with st.expander(f"Frame {r.frame_number}  —  {format_timestamp(r.timestamp_sec)}"):
                st.code(r.text, language=None)

        # --- Export options ---
        st.subheader("Export")
        export_col1, export_col2 = st.columns(2)

        plain_text = "\n\n".join(
            f"[{format_timestamp(r.timestamp_sec)}]\n{r.text}" for r in results
        )
        export_col1.download_button(
            "Download as TXT",
            data=plain_text,
            file_name="ocr_results.txt",
            mime="text/plain",
            use_container_width=True,
        )

        json_data = json.dumps(
            [
                {
                    "frame": r.frame_number,
                    "timestamp": format_timestamp(r.timestamp_sec),
                    "timestamp_sec": round(r.timestamp_sec, 3),
                    "text": r.text,
                }
                for r in results
            ],
            indent=2,
        )
        export_col2.download_button(
            "Download as JSON",
            data=json_data,
            file_name="ocr_results.json",
            mime="application/json",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
