# -*- coding: utf-8 -*-
"""
Segmentation evaluation + pixel-level confusion matrix (TEST split only).

Run (project root theke):
  python ai_models\segmentation\segmentation_confusion_matrix.py
  python ai_models\segmentation\segmentation_confusion_matrix.py --img-dir "D:\imgs" --mask-dir "D:\masks"
  python ai_models\segmentation\segmentation_confusion_matrix.py --fullres      (original resolution e mapbe)
  python ai_models\segmentation\segmentation_confusion_matrix.py --thr 0.5

Output: models\segmentation\eval\
  confusion_matrix.png, dice_histogram.png, worst_cases.png,
  per_image_metrics.csv, summary.json
"""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# CONFIG
# =====================================================================
ROOT = Path(__file__).resolve().parents[2]            # F:\SkinSense-AI
SEG_DIR = ROOT / "models" / "segmentation"
MODEL_CANDIDATES = [
    SEG_DIR / "isic_unet_mnv2_best.keras",
    SEG_DIR / "isic_unet_mnv2_best.h5",
    SEG_DIR / "isic_unet_split_best.keras",
]
SPLIT_CSV = ROOT / "ai_models" / "segmentation" / "splits" / "isic_segmentation_split.csv"
THRESHOLD_JSON = SEG_DIR / "threshold_report.json"
OUT_DIR = SEG_DIR / "eval"

BATCH_SIZE = 16
FLIP_TTA = True
N_WORST = 6
EPS = 1e-9


# =====================================================================
# Helpers
# =====================================================================
def read_threshold():
    try:
        d = json.load(open(THRESHOLD_JSON, "r", encoding="utf-8"))
        for k in ("best_threshold", "threshold", "best_thr", "selected_threshold"):
            if k in d:
                return float(d[k])
    except Exception:
        pass
    return 0.40


def pick_dir(title):
    import tkinter as tk
    from tkinter import filedialog
    r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
    p = filedialog.askdirectory(title=title)
    r.destroy()
    if not p:
        raise SystemExit("Cancelled.")
    return Path(p)


def index_folder(folder, strip_suffix=None):
    """stem -> path. strip_suffix: mask file er naam e _segmentation thakle bad dey."""
    idx = {}
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            stem = p.stem
            if strip_suffix and stem.endswith(strip_suffix):
                stem = stem[: -len(strip_suffix)]
            idx.setdefault(stem, p)
    return idx


def resolve(p):
    p = Path(str(p))
    if p.is_file():
        return p
    q = ROOT / p
    return q if q.is_file() else None


def load_test_items(img_dir_arg, mask_dir_arg):
    if not SPLIT_CSV.exists():
        raise SystemExit(f"Split CSV nai: {SPLIT_CSV}")
    df = pd.read_csv(SPLIT_CSV)
    low = {c.lower(): c for c in df.columns}

    split_col = next((low[k] for k in ("split", "subset", "set", "partition") if k in low), None)
    if split_col is None:
        raise SystemExit(f"Split column pawa jayni. CSV columns: {list(df.columns)}")
    df = df[df[split_col].astype(str).str.lower().isin(["test", "testing"])].reset_index(drop=True)
    print(f"Test rows: {len(df)}")
    if len(df) == 0:
        raise SystemExit("CSV te 'test' split nai.")

    img_col = next((low[k] for k in ("image_path", "img_path", "filepath", "file_path") if k in low), None)
    msk_col = next((low[k] for k in ("mask_path", "mask", "segmentation_path", "gt_path") if k in low), None)

    items = []
    if img_col and msk_col:
        for _, r in df.iterrows():
            ip, mp = resolve(r[img_col]), resolve(r[msk_col])
            if ip and mp:
                items.append((ip.stem, ip, mp))
    if not items:
        id_col = next((low[k] for k in ("image_id", "image", "id", "filename", "file", "name")
                       if k in low), None)
        if id_col is None:
            raise SystemExit(f"Image id column pawa jayni. CSV columns: {list(df.columns)}")
        img_dir = Path(img_dir_arg) if img_dir_arg else pick_dir("Original IMAGE folder select koro")
        msk_dir = Path(mask_dir_arg) if mask_dir_arg else pick_dir("Ground-truth MASK folder select koro")
        iidx = index_folder(img_dir)
        midx = index_folder(msk_dir, strip_suffix="_segmentation")
        for v in df[id_col].astype(str):
            stem = Path(v).stem
            if stem in iidx and stem in midx:
                items.append((stem, iidx[stem], midx[stem]))
    print(f"Image+mask pair paoa gese: {len(items)}/{len(df)}")
    if not items:
        raise SystemExit("Kono pair pawa jayni. --img-dir / --mask-dir thik koro.")
    return items


def load_gt(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def predict_prob(model, x):
    p = model(x, training=False).numpy()[..., 0]
    if FLIP_TTA:
        pf = model(x[:, :, ::-1, :], training=False).numpy()[..., 0][:, :, ::-1]
        p = (p + pf) / 2.0
    return p


def confusion_counts(pred, gt):
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    return tp, fp, fn, tn


def metrics_from(tp, fp, fn, tn):
    dice = (2 * tp + EPS) / (2 * tp + fp + fn + EPS)
    iou = (tp + EPS) / (tp + fp + fn + EPS)
    prec = (tp + EPS) / (tp + fp + EPS)
    rec = (tp + EPS) / (tp + fn + EPS)
    spec = (tn + EPS) / (tn + fp + EPS)
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return dict(dice=dice, iou=iou, precision=prec, recall=rec,
                specificity=spec, pixel_acc=acc)


# =====================================================================
# Plots
# =====================================================================
def plot_cm(tp, fp, fn, tn, path, title):
    cm = np.array([[tp, fn], [fp, tn]], dtype=np.float64)       # row=actual, col=pred
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = ["Lesion", "Background"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    names = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{int(cm[i, j]):,}\n({norm[i, j] * 100:.1f}%)",
                    ha="center", va="center", fontsize=12,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_hist(dices, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(dices, bins=20, range=(0, 1), color="#2a9d8f", edgecolor="white")
    ax.axvline(np.mean(dices), color="red", ls="--", label=f"mean {np.mean(dices):.3f}")
    ax.axvline(np.median(dices), color="orange", ls="--", label=f"median {np.median(dices):.3f}")
    ax.set_xlabel("Per-image Dice"); ax.set_ylabel("Number of images")
    ax.set_title("Dice distribution (test set)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_worst(rows, vis, path):
    k = min(N_WORST, len(rows))
    fig, axes = plt.subplots(k, 3, figsize=(8, 2.7 * k))
    axes = np.atleast_2d(axes)
    for r in range(k):
        name = rows[r]["image"]
        img, gt, pred = vis[name]
        ov = img.copy()
        ov[pred] = (0.5 * ov[pred] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        for c, (im_, t) in enumerate([(img, name), (gt, "Ground truth"),
                                      (ov, f"Prediction  Dice={rows[r]['dice']:.3f}")]):
            axes[r, c].imshow(im_, cmap="gray" if im_.ndim == 2 else None)
            axes[r, c].set_title(t, fontsize=9); axes[r, c].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# =====================================================================
# Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--fullres", action="store_true",
                    help="original GT resolution e mapo (dhimi, kintu beshi honest)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thr = args.thr if args.thr is not None else read_threshold()

    model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if model_path is None:
        raise SystemExit("Segmentation model pawa jayni.")
    print("Model     :", model_path.name)
    model = tf.keras.models.load_model(model_path, compile=False)
    h, w = model.input_shape[1:3]
    print(f"Input size: {w}x{h} | threshold: {thr:.2f} | flip TTA: {FLIP_TTA} | "
          f"fullres: {args.fullres}")

    items = load_test_items(args.img_dir, args.mask_dir)

    tot = np.zeros(4, dtype=np.int64)       # tp fp fn tn
    rows, vis = [], {}

    for s in range(0, len(items), BATCH_SIZE):
        chunk = items[s:s + BATCH_SIZE]
        imgs_small, gts = [], []
        for name, ip, mp in chunk:
            im = Image.open(ip).convert("RGB")
            imgs_small.append(np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.uint8))
            gts.append(load_gt(mp))
        x = np.stack(imgs_small).astype(np.float32) / 255.0
        probs = predict_prob(model, x)

        for (name, ip, mp), img_s, gt_full, p in zip(chunk, imgs_small, gts, probs):
            if args.fullres:
                gh, gw = gt_full.shape
                p_up = np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                                  .resize((gw, gh), Image.BILINEAR))
                pred, gt = p_up > thr, gt_full
            else:
                gt = np.asarray(Image.fromarray(gt_full.astype(np.uint8) * 255)
                                .resize((w, h), Image.NEAREST)) > 127
                pred = p > thr

            tp, fp, fn, tn = confusion_counts(pred, gt)
            tot += np.array([tp, fp, fn, tn])
            m = metrics_from(tp, fp, fn, tn)
            rows.append(dict(image=name, tp=tp, fp=fp, fn=fn, tn=tn,
                             gt_area_pct=100 * gt.mean(), pred_area_pct=100 * pred.mean(), **m))
            # visualization hamesha model-size e
            gt_s = np.asarray(Image.fromarray(gt_full.astype(np.uint8) * 255)
                              .resize((w, h), Image.NEAREST)) > 127
            vis[name] = (img_s, gt_s, p > thr)
        print(f"\r  processed {min(s + BATCH_SIZE, len(items))}/{len(items)}", end="", flush=True)
    print()

    df = pd.DataFrame(rows).sort_values("dice").reset_index(drop=True)
    df.to_csv(OUT_DIR / "per_image_metrics.csv", index=False)

    tp, fp, fn, tn = [int(v) for v in tot]
    g = metrics_from(tp, fp, fn, tn)
    d = df["dice"].values
    summary = {
        "n_images": int(len(df)),
        "model": model_path.name,
        "threshold": thr,
        "flip_tta": FLIP_TTA,
        "resolution": "original" if args.fullres else f"{w}x{h}",
        "mean_dice": float(d.mean()),
        "median_dice": float(np.median(d)),
        "mean_iou": float(df["iou"].mean()),
        "mean_precision": float(df["precision"].mean()),
        "mean_recall": float(df["recall"].mean()),
        "n_dice_below_0.7": int((d < 0.7).sum()),
        "n_dice_below_0.5": int((d < 0.5).sum()),
        "global_pixel_metrics": g,
        "global_counts": dict(TP=tp, FP=fp, FN=fn, TN=tn),
    }
    json.dump(summary, open(OUT_DIR / "summary.json", "w", encoding="utf-8"), indent=2)

    plot_cm(tp, fp, fn, tn, OUT_DIR / "confusion_matrix.png",
            f"Pixel-level confusion matrix (test, n={len(df)})")
    plot_hist(d, OUT_DIR / "dice_histogram.png")
    plot_worst(df.head(N_WORST).to_dict("records"), vis, OUT_DIR / "worst_cases.png")

    print("\n================ SEGMENTATION TEST RESULTS ================")
    print(f"Images              : {len(df)}   (resolution: {summary['resolution']}, thr={thr:.2f})")
    print(f"Mean Dice           : {d.mean():.4f}")
    print(f"Median Dice         : {np.median(d):.4f}")
    print(f"Mean IoU            : {df['iou'].mean():.4f}")
    print(f"Mean Precision      : {df['precision'].mean():.4f}")
    print(f"Mean Recall         : {df['recall'].mean():.4f}")
    print(f"Dice < 0.7          : {(d < 0.7).sum()} / {len(df)}")
    print(f"Dice < 0.5          : {(d < 0.5).sum()} / {len(df)}")
    print("\nPixel confusion matrix (all test pixels):")
    tot_px = tp + fp + fn + tn
    print(f"  TP={tp:,} ({100 * tp / tot_px:.2f}%)   FN={fn:,} ({100 * fn / tot_px:.2f}%)")
    print(f"  FP={fp:,} ({100 * fp / tot_px:.2f}%)   TN={tn:,} ({100 * tn / tot_px:.2f}%)")
    print(f"  Lesion pixel-er koto % pawa gese (recall): {100 * tp / max(tp + fn, 1):.2f}%")
    print(f"  Mask-er koto % shotti lesion (precision) : {100 * tp / max(tp + fp, 1):.2f}%")
    print(f"  FN vs FP: {'miss beshi (under-segment)' if fn > fp else 'extra beshi (over-segment)'}")
    print(f"\nSaved to: {OUT_DIR}")


if __name__ == "__main__":
    main()