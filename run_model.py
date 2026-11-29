"""Chạy 1 model. Ví dụ:  python run_model.py --model tesseract --limit 5"""
import argparse
import sys

import config as C
from common import run_engine
from engines import ENGINES

# Không dùng 3: trên Windows abort() (vd. crash OMP/C++) cũng trả về 3
EXIT_MISSING_DEP = 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ENGINES))
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu mỗi category (smoke test)")
    ap.add_argument("--no-retry-errors", action="store_true", help="không chạy lại ảnh đã bị lỗi")
    a = ap.parse_args()
    try:
        run_engine(ENGINES[a.model](), a.model, limit=a.limit, retry_errors=not a.no_retry_errors)
    except KeyboardInterrupt:
        print(f"\n[{a.model}] bị dừng (Ctrl+C). Kết quả đã lưu, lần sau chạy sẽ tiếp tục.")
        sys.exit(130)
    except ImportError as e:
        print(f"[{a.model}] thiếu thư viện: {e}. Xem README để cài.")
        sys.exit(EXIT_MISSING_DEP)


if __name__ == "__main__":
    main()
