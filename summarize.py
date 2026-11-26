"""Gộp kết quả các model -> bảng so sánh + biểu đồ + ví dụ định tính (cho báo cáo).
Chạy:  python summarize.py            (tự chạy cuối run_all.py)
       python summarize.py --all-samples   (không lọc về tập ảnh chung)"""
import argparse
import json

import pandas as pd

import config as C
from common import load_results

METRICS = ["cer", "wer", "token_precision", "token_recall", "token_f1", "latency_sec"]


def agg(df, by):
    g = df.groupby(by, dropna=False)
    out = g.agg(n=("sample_id", "count"), **{f"mean_{m}": (m, "mean") for m in METRICS}).reset_index()
    return out.round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-samples", action="store_true",
                    help="mặc định chỉ so sánh trên các ảnh mà MỌI model đều chạy ok")
    a = ap.parse_args()

    frames, status = [], []
    for m in C.MODEL_ORDER:
        df = load_results(C.OUTPUT_DIR / m / "per_image_results.csv")
        if df.empty:
            continue
        df["model"] = m
        ok = df[df["status"] == "ok"]
        status.append({"model": m, "ok": len(ok), "errors": int((df["status"] == "error").sum())})
        if len(ok):
            frames.append(ok)
    if not frames:
        print("[summary] chưa có kết quả nào.")
        return
    allok = pd.concat(frames, ignore_index=True)
    for c in METRICS:
        allok[c] = pd.to_numeric(allok[c], errors="coerce")

    if not a.all_samples and allok["model"].nunique() > 1:
        common = set.intersection(*(set(g["sample_id"]) for _, g in allok.groupby("model")))
        allok = allok[allok["sample_id"].isin(common)]
        print(f"[summary] so sánh trên {len(common)} ảnh chung giữa {allok['model'].nunique()} model")

    out = C.OUTPUT_DIR / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    overall = agg(allok, ["model"])
    overall = overall.merge(pd.DataFrame(status), on="model", how="left")
    overall["type"] = overall["model"].map(lambda m: C.MODEL_INFO[m]["type"])
    overall["approx_params"] = overall["model"].map(lambda m: C.MODEL_INFO[m]["approx_params"])
    overall["device"] = overall["model"].map(lambda m: C.MODEL_INFO[m]["device"])
    if "possibly_truncated" in allok:
        tr = allok.assign(t=allok["possibly_truncated"].astype(str).str.lower().eq("true")).groupby("model")["t"].sum()
        overall["n_truncated"] = overall["model"].map(tr).fillna(0).astype(int)
    overall = overall.sort_values("mean_cer")
    by_cat = agg(allok, ["model", "category"])
    by_type = agg(allok, ["model", "category", "occlusion_type"])
    by_den = agg(allok, ["model", "category", "occlusion_density"])

    overall.to_csv(out / "overall.csv", index=False)
    by_cat.to_csv(out / "by_category.csv", index=False)
    by_type.to_csv(out / "by_occlusion_type.csv", index=False)
    by_den.to_csv(out / "by_density.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== OVERALL (macro mean theo ảnh) ===")
    print(overall.to_string(index=False))
    print("\n=== TEXT vs NONTEXT ===")
    print(by_cat.pivot(index="model", columns="category", values=["mean_cer", "mean_wer", "mean_token_f1"]).round(4))

    # Ví dụ định tính: 2 tốt nhất + 2 tệ nhất theo WER mỗi model
    q = []
    for m, g in allok.groupby("model"):
        g = g.sort_values("wer")
        for kind, part in (("best", g.head(2)), ("worst", g.tail(2))):
            for r in part.itertuples():
                q.append({"model": m, "kind": kind, "sample_id": r.sample_id, "category": r.category,
                          "occlusion_type": r.occlusion_type, "cer": r.cer, "wer": r.wer,
                          "gt_head": str(r.ground_truth)[:400], "pred_head": str(r.prediction)[:400]})
    pd.DataFrame(q).to_csv(out / "qualitative_examples.csv", index=False)

    # Biểu đồ
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        p = by_cat.pivot(index="model", columns="category", values="mean_cer")
        ax = p.plot(kind="bar", figsize=(8, 4), rot=0, title="Mean CER: text vs nontext occlusion")
        ax.set_ylabel("CER (lower is better)")
        plt.tight_layout(); plt.savefig(out / "cer_by_category.png", dpi=150); plt.close()

        p = by_cat.pivot(index="model", columns="category", values="mean_wer")
        ax = p.plot(kind="bar", figsize=(8, 4), rot=0, title="Mean WER: text vs nontext occlusion")
        ax.set_ylabel("WER (lower is better)")
        plt.tight_layout(); plt.savefig(out / "wer_by_category.png", dpi=150); plt.close()

        p = agg(allok, ["model", "occlusion_type"]).pivot(index="occlusion_type", columns="model", values="mean_wer")
        ax = p.plot(kind="barh", figsize=(9, 6), title="Mean WER by occlusion type")
        ax.set_xlabel("WER (lower is better)")
        plt.tight_layout(); plt.savefig(out / "wer_by_occlusion_type.png", dpi=150); plt.close()

        fig, ax = plt.subplots(figsize=(7, 5))
        for r in overall.itertuples():
            ax.scatter(r.mean_latency_sec, r.mean_token_f1, s=80)
            ax.annotate(r.model, (r.mean_latency_sec, r.mean_token_f1), xytext=(5, 5), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("Mean latency per page (s, log)"); ax.set_ylabel("Token F1")
        ax.set_title("Accuracy vs inference time"); ax.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(out / "f1_vs_latency.png", dpi=150); plt.close()
    except Exception as e:
        print("[summary] không vẽ được biểu đồ:", e)

    (out / "summary.json").write_text(json.dumps(overall.to_dict("records"), indent=2, default=str), encoding="utf-8")
    print(f"\n[summary] đã lưu vào {out}")


if __name__ == "__main__":
    main()
