"""Tải dữ liệu, chọn 1000 ảnh, metric, và vòng lặp chạy có resume."""
import csv
import random
import re
import shutil
import sys
import tarfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config as C

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# ----------------------------------------------------------------- data
def _extract_flat(archive_path, destination: Path, suffix: str) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for m in tqdm(tar, desc=f"Extract {destination.parent.name}/{destination.name}", leave=False):
            if not m.isfile() or not m.name.lower().endswith(suffix):
                continue
            target = destination / Path(m.name).name   # bỏ path trong archive (an toàn)
            if not target.exists():
                src = tar.extractfile(m)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
            n += 1
    return n


def download_test_data():
    from huggingface_hub import hf_hub_download
    for cat in C.CATEGORIES:
        expected = 6000 if cat == "text" else 3000
        for kind, suffix in (("img", ".jpg"), ("gt", ".txt")):
            target = C.DATA_ROOT / cat / kind
            existing = len(list(target.glob(f"*{suffix}"))) if target.exists() else 0
            if existing >= expected:
                print(f"[data] dùng lại {cat}/{kind}: {existing} files")
                continue
            print(f"[data] tải test/{cat}/{kind}.tar.gz ...")
            tar_path = hf_hub_download(repo_id=C.REPO_ID, repo_type="dataset",
                                       filename=f"test/{cat}/{kind}.tar.gz")
            n = _extract_flat(tar_path, target, suffix)
            print(f"[data]   {cat}/{kind}: {n:,} files -> {target}")


def parse_occlusion_metadata(stem: str):
    parts = stem.split("__", 2)
    return {"occlusion_type": parts[0] if parts else "unknown",
            "occlusion_density": parts[1] if len(parts) > 1 else "unknown"}


def build_manifest(force=False):
    """Chọn 667 text + 333 nontext (seed 42, cùng cách chọn với notebook) và lưu lại."""
    if C.MANIFEST_CSV.exists() and not force:
        return pd.read_csv(C.MANIFEST_CSV)
    download_test_data()
    rng = random.Random(C.RANDOM_SEED)
    rows = []
    for cat in C.CATEGORIES:
        imgs = {p.stem: p for p in (C.DATA_ROOT / cat / "img").glob("*.jpg")}
        gts = {p.stem: p for p in (C.DATA_ROOT / cat / "gt").glob("*.txt")}
        common = sorted(imgs.keys() & gts.keys())
        k = C.SAMPLES_PER_CATEGORY[cat]
        if len(common) < k:
            raise RuntimeError(f"{cat}: chỉ có {len(common)} cặp ảnh/gt, cần {k}")
        for stem in rng.sample(common, k):
            rows.append({"category": cat, "sample_id": stem,
                         "image_path": str(imgs[stem].resolve()),
                         "gt_path": str(gts[stem].resolve()),
                         **parse_occlusion_metadata(stem)})
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.MANIFEST_CSV, index=False)
    print(f"[data] manifest: {len(df)} ảnh -> {C.MANIFEST_CSV}")
    print(df.groupby("category").size().to_string())
    return df


# ----------------------------------------------------------------- metrics
def read_gt_tokens(gt_path: str):
    tokens = []
    with open(gt_path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) == 10 and fields[0].strip():
                tokens.append(fields[0].strip())
    return tokens


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text.casefold() if C.NORMALIZE_CASE else text


def bag_of_words_prf(ref: str, hyp: str):
    r, h = Counter(ref.split()), Counter(hyp.split())
    matched = sum((r & h).values())
    rn, hn = sum(r.values()), sum(h.values())
    p = matched / hn if hn else (1.0 if rn == 0 else 0.0)
    rc = matched / rn if rn else (1.0 if hn == 0 else 0.0)
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return p, rc, f1


def compute_metrics(gt: str, pred: str):
    from jiwer import cer, wer
    ref, hyp = clean_text(gt), clean_text(pred)
    if not ref:
        raise ValueError("GT rỗng")
    p, r, f1 = bag_of_words_prf(ref, hyp)
    return {"cer": float(cer(ref, hyp)) if hyp else 1.0,
            "wer": float(wer(ref, hyp)) if hyp else 1.0,
            "token_precision": p, "token_recall": r, "token_f1": f1,
            "gt_words": len(ref.split()), "pred_words": len(hyp.split())}


# ----------------------------------------------------------------- reading order
def boxes_to_text(items):
    """items: list (x0, y0, x1, y1, text). Gom theo dòng (trên->dưới), trong dòng trái->phải."""
    items = [it for it in items if str(it[4]).strip()]
    if not items:
        return ""
    heights = sorted(max(1.0, it[3] - it[1]) for it in items)
    tol = 0.5 * heights[len(heights) // 2]
    items.sort(key=lambda it: (it[1] + it[3]) / 2)
    lines, cur, cur_y = [], [], None
    for it in items:
        yc = (it[1] + it[3]) / 2
        if cur and abs(yc - cur_y) > tol:
            lines.append(cur)
            cur = []
        cur.append(it)
        cur_y = sum((a[1] + a[3]) / 2 for a in cur) / len(cur)
    lines.append(cur)
    return "\n".join(" ".join(str(a[4]).strip() for a in sorted(ln, key=lambda a: a[0])) for ln in lines)


# ----------------------------------------------------------------- runner
FIELDS = ["model", "category", "sample_id", "occlusion_type", "occlusion_density",
          "image_path", "gt_path", "status", "error", "latency_sec", "generated_tokens",
          "possibly_truncated", "cer", "wer", "token_precision", "token_recall", "token_f1",
          "gt_words", "pred_words", "prediction", "ground_truth"]


def load_results(csv_path: Path) -> pd.DataFrame:
    """Đọc kết quả, mỗi sample_id giữ 1 dòng (ưu tiên 'ok', rồi dòng mới nhất)."""
    if not csv_path.exists():
        return pd.DataFrame(columns=FIELDS)
    df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")
    if df.empty:
        return df
    df["_ok"] = (df["status"] == "ok").astype(int)
    df["_ord"] = range(len(df))
    df = df.sort_values(["_ok", "_ord"]).drop_duplicates("sample_id", keep="last")
    return df.drop(columns=["_ok", "_ord"]).sort_values("sample_id").reset_index(drop=True)


def run_engine(engine, model_name: str, limit=None, retry_errors=True):
    manifest = build_manifest()
    if limit:
        manifest = manifest.groupby("category", sort=False).head(limit)
    out_dir = C.OUTPUT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_image_results.csv"

    prev = load_results(csv_path)
    done_status = {"ok"} if retry_errors else {"ok", "error"}
    done = set(prev.loc[prev["status"].isin(done_status), "sample_id"]) if len(prev) else set()
    todo = manifest[~manifest["sample_id"].isin(done)]
    print(f"[{model_name}] đã xong {len(done)}/{len(manifest)}, còn {len(todo)}")
    if todo.empty:
        return csv_path

    engine.load()
    new_file = not csv_path.exists()
    n_err = 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for s in tqdm(todo.to_dict("records"), desc=model_name):
            row = {**s, "model": model_name}
            try:
                t0 = time.perf_counter()
                pred, extra = engine.predict(s["image_path"])
                row["latency_sec"] = time.perf_counter() - t0
                gt = " ".join(read_gt_tokens(s["gt_path"]))
                row.update(extra or {})
                row.update({"status": "ok", "prediction": pred, "ground_truth": gt,
                            **compute_metrics(gt, pred)})
            except KeyboardInterrupt:
                raise
            except Exception as e:  # lỗi 1 ảnh -> ghi lại rồi chạy tiếp
                n_err += 1
                row.update({"status": "error", "error": repr(e)[:500]})
                tqdm.write(f"[{model_name}] lỗi {s['sample_id']}: {e!r}"[:300])
            w.writerow(row)
            f.flush()
    print(f"[{model_name}] xong. Lỗi trong lượt này: {n_err}")
    return csv_path
