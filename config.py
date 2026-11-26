"""Cấu hình chung cho benchmark OPRB chạy local (RTX 3050 6GB)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPO_ID = "kpurkayastha/OPRB"
DATA_ROOT = Path(os.environ.get("OPRB_DATA", ROOT / "data"))      # nơi giải nén test set
OUTPUT_DIR = Path(os.environ.get("OPRB_OUT", ROOT / "results"))    # kết quả từng model
MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"                         # 1000 ảnh cố định cho mọi model

CATEGORIES = ["text", "nontext"]
# 1000 ảnh, giữ đúng tỉ lệ 6000:3000 của test set (giống notebook gốc)
SAMPLES_PER_CATEGORY = {"text": 667, "nontext": 333}
RANDOM_SEED = 42
NORMALIZE_CASE = True

# Thứ tự chạy: model nhẹ trước, VLM nặng chạy cuối
MODEL_ORDER = ["tesseract", "easyocr", "paddleocr", "doctr", "qwen2_5_vl_3b"]

# ---- Tesseract ----
# Windows: cài từ https://github.com/UB-Mannheim/tesseract/wiki rồi để đường dẫn mặc định,
# hoặc set biến môi trường TESSERACT_CMD
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe" if os.name == "nt" else "tesseract",
)
TESSERACT_CONFIG = "--oem 1 --psm 3"   # LSTM engine, auto page segmentation

# ---- docTR ----
DOCTR_DET_ARCH = "db_mobilenet_v3_large"
DOCTR_RECO_ARCH = "crnn_mobilenet_v3_large"

# ---- Qwen2.5-VL-3B (chỉnh cho 6GB VRAM) ----
QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_MIN_PIXELS = 256 * 28 * 28
QWEN_MAX_PIXELS = 1024 * 28 * 28      # notebook dùng 1280*28*28; giảm để vừa 6GB
QWEN_FALLBACK_MAX_PIXELS = 640 * 28 * 28  # tự hạ xuống mức này nếu 1 ảnh bị OOM
QWEN_MAX_NEW_TOKENS = 1536            # notebook dùng 2048; giảm để nhanh hơn
QWEN_REPETITION_PENALTY = 1.05        # chống lặp vô hạn (nguyên nhân chính làm chậm)
OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)

# Thông tin để viết phần Efficiency analysis trong báo cáo (số tham số xấp xỉ)
MODEL_INFO = {
    "tesseract":     {"type": "OCR", "device": "CPU", "approx_params": "~1.4M (LSTM eng)"},
    "easyocr":       {"type": "OCR", "device": "GPU", "approx_params": "~24M (CRAFT 20M + CRNN 4M)"},
    "paddleocr":     {"type": "OCR", "device": "CPU/GPU", "approx_params": "~10M (PP-OCR mobile det+rec)"},
    "doctr":         {"type": "OCR", "device": "GPU", "approx_params": "~8M (DB-MobileNetV3 + CRNN-MobileNetV3)"},
    "qwen2_5_vl_3b": {"type": "VLM", "device": "GPU", "approx_params": "3.75B (NF4 4-bit)"},
}
