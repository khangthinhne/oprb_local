"""5 engine OCR/VLM. Mỗi engine: load() và predict(image_path) -> (text, extra_dict).
Import thư viện nằm bên trong load() để thiếu 1 thư viện không làm hỏng model khác."""
import math

import config as C
from common import boxes_to_text


def _cuda_ok():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class Tesseract:
    def load(self):
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = C.TESSERACT_CMD
        print("Tesseract", pytesseract.get_tesseract_version())
        self.pt = pytesseract

    def predict(self, path):
        from PIL import Image
        with Image.open(path) as im:
            img = im.convert("RGB")
        text = self.pt.image_to_string(img, lang="eng", config=C.TESSERACT_CONFIG, timeout=180)
        return text, {}


class EasyOCR:
    def load(self):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=_cuda_ok(), verbose=False)

    def predict(self, path):
        res = self.reader.readtext(path, detail=1, paragraph=False, batch_size=8)
        items = []
        for box, text, _conf in res:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            items.append((min(xs), min(ys), max(xs), max(ys), text))
        return boxes_to_text(items), {}


class PaddleOCRv:
    """PaddleOCR 3.x. Tự dùng GPU nếu cài paddlepaddle-gpu (nhanh ~30-50x so với CPU)."""
    def load(self):
        import sys
        # paddlex -> modelscope import torch; torch và paddle-gpu mang 2 bản cuDNN khác nhau,
        # nạp cả 2 trong cùng process sẽ lỗi WinError 127. Process này chỉ chạy paddle nên chặn torch.
        if "torch" not in sys.modules:
            sys.modules["torch"] = None
        import paddle
        from paddleocr import PaddleOCR
        gpu = paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        device = "gpu:0" if gpu else "cpu"
        if not gpu:
            print("[paddleocr] CẢNH BÁO: đang chạy CPU (rất chậm ~15-30s/ảnh). "
                  "Cài paddlepaddle-gpu, xem README.")
        print(f"[paddleocr] paddle {paddle.__version__}, device={device}")
        self.ocr = PaddleOCR(
            lang="en",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_recognition_batch_size=16,
            device=device,
            enable_mkldnn=False,  # oneDNN của paddle 3.2/3.3 trên CPU lỗi PIR (ConvertPirAttribute2RuntimeAttribute)
        )
        self.v3 = True

    def predict(self, path):
        items = []
        if self.v3:
            for r in self.ocr.predict(path):
                texts, boxes = r["rec_texts"], r["rec_boxes"]
                for t, b in zip(texts, boxes):
                    items.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), t))
        else:
            res = self.ocr.ocr(path, cls=False)
            for line in (res[0] or []) if res else []:
                box, (t, _s) = line
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                items.append((min(xs), min(ys), max(xs), max(ys), t))
        return boxes_to_text(items), {}


class DocTR:
    def load(self):
        import os
        # docTR mặc định tạo ThreadPool mỗi lần predict -> trên Windows rò ~250 thread/ảnh,
        # sau vài trăm ảnh: "OMP: Error #137: Cannot create thread". Tắt đi là hết.
        os.environ["DOCTR_MULTIPROCESSING_DISABLE"] = "TRUE"
        from doctr.models import ocr_predictor
        m = ocr_predictor(det_arch=C.DOCTR_DET_ARCH, reco_arch=C.DOCTR_RECO_ARCH,
                          pretrained=True, assume_straight_pages=True)
        self.model = m.cuda() if _cuda_ok() else m

    def predict(self, path):
        import torch
        from doctr.io import DocumentFile
        doc = DocumentFile.from_images([path])
        with torch.inference_mode():
            result = self.model(doc)
        return result.render(), {}


class QwenVL:
    def load(self):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        assert torch.cuda.is_available(), "Qwen cần GPU CUDA (cài torch bản CUDA)"
        self.torch = torch
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        self.processor = AutoProcessor.from_pretrained(
            C.QWEN_MODEL_ID, min_pixels=C.QWEN_MIN_PIXELS, max_pixels=C.QWEN_MAX_PIXELS)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            C.QWEN_MODEL_ID, quantization_config=q, torch_dtype=torch.float16,
            device_map="cuda:0", attn_implementation="sdpa").eval()
        print(f"VRAM sau khi load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": C.OCR_PROMPT}]}]
        self.prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _generate(self, image):
        torch = self.torch
        inputs = self.processor(text=[self.prompt], images=[image], padding=True,
                                return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=C.QWEN_MAX_NEW_TOKENS, do_sample=False,
                                      repetition_penalty=C.QWEN_REPETITION_PENALTY)
        new = out[0, inputs["input_ids"].shape[-1]:]
        text = self.processor.decode(new, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False).strip()
        n = int(new.numel())
        del inputs, out, new
        return text, n

    def predict(self, path):
        from PIL import Image
        torch = self.torch
        with Image.open(path) as im:
            image = im.convert("RGB")
        reduced = False
        try:
            text, n = self._generate(image)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            w, h = image.size
            s = math.sqrt(C.QWEN_FALLBACK_MAX_PIXELS / (w * h))
            if s < 1:
                image = image.resize((int(w * s), int(h * s)), Image.BICUBIC)
            reduced = True
            text, n = self._generate(image)   # nếu vẫn OOM -> ghi lỗi, ảnh sau chạy tiếp
        finally:
            torch.cuda.empty_cache()
        return text, {"generated_tokens": n, "possibly_truncated": n >= C.QWEN_MAX_NEW_TOKENS,
                      "error": "OOM -> reduced resolution" if reduced else ""}


ENGINES = {
    "tesseract": Tesseract,
    "easyocr": EasyOCR,
    "paddleocr": PaddleOCRv,
    "doctr": DocTR,
    "qwen2_5_vl_3b": QwenVL,
}
