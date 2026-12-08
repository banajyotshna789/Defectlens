"""Collect results from all runs into report-ready tables and plots.

Reads   runs/*/test_metrics.json, runs/*/history.csv, runs/*/args.json, results/benchmark.json
Writes  results/summary.md, report/tables/*.tex, report/figures/{curves,data_fraction}.png

Usage:
    python src/compare.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PRETTY = {"faster_rcnn": "Faster R-CNN", "detr": "DETR", "deformable_detr": "Deformable DETR"}


def load_runs(runs_dir):
    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        mf, af = d / "test_metrics.json", d / "args.json"
        if not (mf.exists() and af.exists()):
            continue
        m, a = json.loads(mf.read_text()), json.loads(af.read_text())
        rows.append({"run": d.name, "model": a["model"], "pretrained": a["pretrained"],
                     "fraction": a["train_fraction"], "epochs": a["epochs"], **m})
    return rows


def tex_escape(s):
    return str(s).replace("_", r"\_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--bench", default="results/benchmark.json")
    ap.add_argument("--main-runs", nargs="*", default=None,
                    help="runs for the main table (default: runs named exactly like a model)")
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit("no finished runs found")
    Path("results").mkdir(exist_ok=True)
    tdir, fdir = Path("report/tables"), Path("report/figures")
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    main_names = args.main_runs or [r["run"] for r in runs if r["run"] in PRETTY] or [r["run"] for r in runs]
    main_rows = [r for r in runs if r["run"] in main_names]

    # ---- table 1: accuracy
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Model & mAP & mAP@0.5 & mAP@0.75 & AP$_S$ & Mean IoU & Recall@0.5 \\", r"\midrule"]
    for r in main_rows:
        lines.append(f"{PRETTY.get(r['model'], r['model'])} & {r['mAP']:.3f} & {r['mAP50']:.3f} & "
                     f"{r['mAP75']:.3f} & {r.get('mAP_small', float('nan')):.3f} & "
                     f"{r['mean_matched_IoU']:.3f} & {r['recall@IoU0.5_score0.5']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "accuracy.tex").write_text("\n".join(lines))

    # ---- table 2: per-class AP50
    classes = list(main_rows[0]["per_class"].keys())
    lines = [r"\begin{tabular}{l" + "c" * len(main_rows) + "}", r"\toprule",
             "Class & " + " & ".join(PRETTY.get(r["model"], r["model"]) for r in main_rows) + r" \\",
             r"\midrule"]
    for c in classes:
        lines.append(tex_escape(c) + " & " + " & ".join(f"{r['per_class'][c]['AP50']:.3f}" for r in main_rows)
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "per_class.tex").write_text("\n".join(lines))

    # ---- table 3: efficiency
    bench = {b["run"]: b for b in json.loads(Path(args.bench).read_text())} if Path(args.bench).exists() else {}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & Params (M) & GFLOPs & Latency (ms) & FPS & Train time (min) \\", r"\midrule"]
    for r in main_rows:
        b = bench.get(r["run"], {})
        g = lambda k, f: (f.format(b[k]) if b.get(k) is not None else "--")  # noqa: E731
        lines.append(f"{PRETTY.get(r['model'], r['model'])} & {r['num_params'] / 1e6:.1f} & "
                     f"{g('GFLOPs_per_image', '{:.0f}')} & {g('latency_ms', '{:.1f}')} & {g('FPS', '{:.1f}')} & "
                     f"{r['train_time_s'] / 60:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "efficiency.tex").write_text("\n".join(lines))

    # ---- markdown summary of every run
    df = pd.DataFrame([{k: r[k] for k in ("run", "model", "pretrained", "fraction", "epochs", "mAP", "mAP50",
                                          "mean_matched_IoU", "train_time_s")} for r in runs])
    for b in bench.values():
        df.loc[df.run == b["run"], "FPS"] = b["FPS"]
    Path("results/summary.md").write_text(df.to_markdown(index=False, floatfmt=".4f"))
    print(df.to_string(index=False))

    # ---- training curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in main_rows:
        h = pd.read_csv(Path(args.runs_dir) / r["run"] / "history.csv")
        lab = PRETTY.get(r["model"], r["run"])
        a1.plot(h.epoch, h.train_loss / h.train_loss.iloc[0], label=lab)
        if "val_mAP" in h:
            v = h.dropna(subset=["val_mAP"])
            a2.plot(v.epoch, v.val_mAP, marker="o", label=lab)
    a1.set(xlabel="epoch", ylabel="train loss (relative to epoch 1)", title="Training loss")
    a2.set(xlabel="epoch", ylabel="val mAP@[.5:.95]", title="Validation mAP")
    a1.legend(); a2.legend(); plt.tight_layout(); plt.savefig(fdir / "curves.png", dpi=200); plt.close()

    # ---- data-fraction experiment (if those runs exist)
    frac = [r for r in runs if r["pretrained"] == "coco"]
    models = sorted({r["model"] for r in frac if r["fraction"] < 1.0})
    if models:
        plt.figure(figsize=(4.5, 3.4))
        for mname in models:
            pts = sorted((r["fraction"], r["mAP"]) for r in frac if r["model"] == mname)
            plt.plot([p[0] * 100 for p in pts], [p[1] for p in pts], marker="o", label=PRETTY.get(mname, mname))
        plt.xlabel("% of training data"); plt.ylabel("test mAP@[.5:.95]"); plt.legend(); plt.tight_layout()
        plt.savefig(fdir / "data_fraction.png", dpi=200); plt.close()
    print("Tables -> report/tables/, figures -> report/figures/, summary -> results/summary.md")


if __name__ == "__main__":
    main()
