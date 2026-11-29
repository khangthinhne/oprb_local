# OPRB benchmark local — 5 model trên RTX 3050 6GB

| # | Model | Loại | Chạy trên |
|---|---|---|---|
| 1 | Tesseract 5 (LSTM) | OCR | CPU |
| 2 | EasyOCR (CRAFT + CRNN) | OCR | GPU |
| 3 | PaddleOCR PP-OCRv5 mobile | OCR | GPU |
| 4 | docTR (DB-MobileNetV3 + CRNN-MobileNetV3) | OCR | GPU |
| 5 | Qwen2.5-VL-3B-Instruct NF4 4-bit | VLM | GPU |

Test set: **1000 ảnh** (667 `text` + 333 `nontext`, seed 42, giữ tỉ lệ 2:1 như 9000 ảnh gốc).
Cả 5 model dùng **chung 1 danh sách ảnh** (`results/manifest.csv`) nên so sánh công bằng.

## Cài đặt (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
```

PaddleOCR phải dùng `paddlepaddle-gpu`: bản CPU trên Windows phải tắt oneDNN (lỗi PIR) nên
mất ~15–30 s/ảnh. Nếu lỡ cài bản CPU: `pip uninstall -y paddlepaddle` rồi cài lệnh trên.

Tesseract: cài bản Windows từ https://github.com/UB-Mannheim/tesseract/wiki (để đường dẫn mặc định
`C:\Program Files\Tesseract-OCR\`). Nếu cài chỗ khác: `set TESSERACT_CMD=D:\...\tesseract.exe`.

Kiểm tra GPU: `python -c "import torch; print(torch.cuda.is_available())"` phải ra `True`.

## Chạy

```bat
python run_all.py --limit 3          :: smoke test 3 ảnh/category cho cả 5 model (nên chạy trước)
python run_all.py                    :: chạy thật 1000 ảnh, 5 model lần lượt
python run_all.py --models qwen2_5_vl_3b --max-hours 4   :: chạy Qwen tối đa 4h rồi dừng
python summarize.py                  :: gộp bảng + biểu đồ (run_all tự gọi ở cuối)
```

Lần đầu sẽ tải test set (~vài GB) và trọng số model; các lần sau dùng lại.

## Skip / resume

- Lỗi 1 ảnh → ghi `status=error`, chạy ảnh tiếp theo.
- Model bị crash, thiếu thư viện, hoặc hết `--max-hours` → ghi vào `results/run_status.json`, chạy model kế.
- **Ctrl+C 1 lần** → bỏ qua model đang chạy, sang model kế. **Ctrl+C 2 lần trong 3s** → dừng hết.
- Chạy lại `run_all.py` → mỗi model tự tiếp tục từ ảnh chưa làm (ảnh lỗi được chạy lại; thêm `--no-retry-errors` nếu không muốn).
- Muốn chạy lại từ đầu 1 model: xóa thư mục `results/<model>/`.

## Thời gian ước tính trên RTX 3050 laptop (chỉ là ước lượng)

| Model | /ảnh | 1000 ảnh |
|---|---|---|
| Tesseract | 2–4 s | ~1 h |
| EasyOCR | 1–3 s | ~30–50 phút |
| PaddleOCR mobile (GPU) | ~0.5 s | ~10 phút |
| docTR | 0.5–1.5 s | ~15–25 phút |
| Qwen2.5-VL-3B 4-bit | 30–90 s | **~10–24 h** |

Qwen là phần lâu nhất — nên chạy qua đêm, chia nhiều lượt bằng `--max-hours`. Muốn nhanh hơn: giảm
`QWEN_MAX_NEW_TOKENS` (vd 1024) hoặc `QWEN_MAX_PIXELS` trong `config.py` (đánh đổi độ chính xác; ghi rõ trong báo cáo).

## Thay đổi so với notebook Colab (để ghi vào báo cáo)

- `max_pixels` 1280·28² → **1024·28²**; ảnh nào OOM tự hạ xuống 640·28² (ghi ở cột `error`).
- `max_new_tokens` 2048 → **1536**, thêm `repetition_penalty=1.05` để tránh vòng lặp sinh text vô hạn.
- Prompt, metric (CER, WER, bag-of-words P/R/F1, latency), chuẩn hóa NFKC + casefold giữ nguyên.
- OCR truyền thống: các box được sắp theo dòng (trên→dưới, trái→phải) trước khi so với GT.

## Output (`results/`)

- `<model>/per_image_results.csv` — kết quả từng ảnh (prediction, GT, CER, WER, P/R/F1, latency)
- `comparison/overall.csv` — bảng chính cho báo cáo (kèm số tham số, thiết bị)
- `comparison/by_category.csv` — text vs nontext
- `comparison/by_occlusion_type.csv`, `by_density.csv` — phân tích robustness
- `comparison/qualitative_examples.csv` — 2 ví dụ tốt nhất + 2 tệ nhất mỗi model
- `comparison/*.png` — biểu đồ CER/WER theo category, WER theo loại occlusion, F1 vs latency

Mặc định `summarize.py` chỉ so sánh trên các ảnh mà **mọi model đều chạy ok** (`--all-samples` để tắt).
