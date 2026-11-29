"""Chạy lần lượt 5 model, mỗi model trong 1 process riêng.

- Model nào lỗi / thiếu thư viện / OOM / hết giờ -> ghi lại, chạy model tiếp theo.
- Ctrl+C 1 lần  -> bỏ qua (skip) model đang chạy, sang model kế.
- Ctrl+C 2 lần liên tiếp (trong 3 giây) -> dừng toàn bộ.
- Chạy lại script -> mỗi model tự resume từ ảnh chưa làm.
- Model bị crash giữa chừng (lỗi C++/OMP...) -> tự khởi động lại và resume (tối đa --max-restarts lần).

Ví dụ:
    python run_all.py                       # cả 5 model, 1000 ảnh
    python run_all.py --limit 3             # smoke test 3 ảnh/category
    python run_all.py --models tesseract doctr
    python run_all.py --max-hours 3         # mỗi model tối đa 3 giờ / lượt
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import config as C

HERE = Path(__file__).resolve().parent


def run_one(model, args):
    cmd = [sys.executable, str(HERE / "run_model.py"), "--model", model]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.no_retry_errors:
        cmd.append("--no-retry-errors")
    print(f"\n{'=' * 70}\n>>> {model}   ({datetime.now():%H:%M:%S})\n{'=' * 70}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=HERE)
    deadline = t0 + args.max_hours * 3600 if args.max_hours else None
    while True:
        try:
            timeout = max(1, deadline - time.time()) if deadline else None
            rc = proc.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return "timeout", time.time() - t0
        except KeyboardInterrupt:
            print(f"\n[run_all] Ctrl+C -> skip {model}. Nhấn Ctrl+C lần nữa trong 3s để dừng hẳn.")
            try:
                proc.wait(timeout=15)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                proc.kill()
            try:
                time.sleep(3)
            except KeyboardInterrupt:
                raise SystemExit("[run_all] dừng toàn bộ.")
            return "skipped", time.time() - t0
    status = {0: "done", 13: "missing_dependency", 130: "skipped"}.get(rc, f"crashed(rc={rc})")
    return status, time.time() - t0


def run_with_restarts(model, args):
    total = 0.0
    for attempt in range(args.max_restarts + 1):
        status, sec = run_one(model, args)
        total += sec
        if not status.startswith("crashed") or attempt == args.max_restarts:
            break
        if args.max_hours:
            args = argparse.Namespace(**{**vars(args), "max_hours": max(0.01, args.max_hours - sec / 3600)})
        print(f"[run_all] {model} {status} -> khởi động lại để resume ({attempt + 1}/{args.max_restarts})")
    return status, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODEL_ORDER, choices=C.MODEL_ORDER)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-hours", type=float, default=None, help="giới hạn thời gian mỗi model/lượt")
    ap.add_argument("--no-retry-errors", action="store_true")
    ap.add_argument("--max-restarts", type=int, default=5, help="số lần tự chạy lại khi model crash")
    args = ap.parse_args()

    # Chuẩn bị dữ liệu 1 lần trước (tải + chọn 1000 ảnh)
    from common import build_manifest
    build_manifest()

    log_path = C.OUTPUT_DIR / "run_status.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    for m in args.models:
        status, sec = run_with_restarts(m, args)
        log[m] = {"status": status, "minutes": round(sec / 60, 1), "at": datetime.now().isoformat(timespec="seconds")}
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"[run_all] {m}: {status} ({sec / 60:.1f} phút)")

    print("\n[run_all] Trạng thái:")
    for m, v in log.items():
        print(f"  {m:15s} {v['status']:22s} {v['minutes']} phút")

    subprocess.call([sys.executable, str(HERE / "summarize.py")], cwd=HERE)


if __name__ == "__main__":
    main()
