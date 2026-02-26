# Video OCR

A Streamlit app that extracts text from local video files using your choice of OCR engine.

## Supported OCR Engines

| Engine | Notes |
|---|---|
| **Tesseract** | Fast, lightweight. Requires the Tesseract binary installed on your system. |
| **EasyOCR** | Good accuracy, pure-Python (no system dependency beyond the pip package). |
| **PaddleOCR** | Strong multilingual support and accuracy. |

## Setup

### 1. Install system dependencies

**Tesseract** (required only if you select the Tesseract engine):

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# Windows – download installer from https://github.com/tesseract-ocr/tesseract
```

### 2. Create a virtual environment and install Python packages

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

1. Choose an OCR engine from the sidebar.
2. Upload a video or enter a local file path.
3. Adjust the frame sampling interval (higher = faster but may miss text).
4. Click **Run OCR**.
5. Browse results inline or export as TXT / JSON.
