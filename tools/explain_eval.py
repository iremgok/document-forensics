"""
Açıklanabilirlik değerlendirmesi: Grad-CAM görselleri + **pointing game** (gerçek maskeye göre nicel ölçüm).

Her sahte görüntüde (maskesi olan) iki harita karşılaştırılır:

* **Piksel haritası** (segmentasyon çıktısı): "sahte bölge nerede?"
* **Grad-CAM** (belge skoru / sınıflandırma kafası): "belge skoru neden yüksek?" (``src/explain.py``)

Pointing game (Zhang ve ark., 2018): haritanın en yüksek değerli noktası gerçek sahte bölgenin içine
(``--tolerance`` piksel payıyla) düşüyorsa isabet. Ayrıca **enerji oranı**: haritanın toplam değerinin
sahte bölge içinde kalan payı. Rastgele bir haritanın beklenen isabeti ≈ (paylı) maske alanı oranıdır;
``rastgele_beklenen`` sütunu bu taban çizgisidir.

Kullanım:
    python tools/explain_eval.py --checkpoint checkpoints/stageE_v2/best.pth \\
        --splits checkpoints/stageE_v2/splits.csv --sets test --max-per-source 30 --out results/explain_v2
    python tools/explain_eval.py --checkpoint checkpoints/stageE_v2/best.pth \\
        --splits results/protocol/human_test.csv --sets test --max-per-source 46 --out results/explain_v2_human

Çıktılar: ``pointing_game.csv`` (görüntü başına), ``pointing_summary.csv`` / ``.md`` (kaynak başına),
``panels_<kaynak>.png`` (görüntü | gerçek maske | piksel haritası hata görünümü | Grad-CAM).
Panellerde kişisel veri olabilir: sunumda kullanmadan önce isim/IBAN alanlarını bulanıklaştırın.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import explain_cam, load_calibration_info, predict_raw  # noqa: E402
from src.dataset import read_image_rgb, read_mask  # noqa: E402
from src.explain import cam_overlay, error_map  # noqa: E402
from src.models import load_model  # noqa: E402

SOURCE_LABELS = {"synthetic": "Sentetik", "real_forged": "Gerçek + otomatik sahte",
                 "human_forged": "İnsan yapımı (Canva)"}


def pointing(heat: np.ndarray, gt: np.ndarray, gt_dilated: np.ndarray) -> tuple[bool, float]:
    y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
    total = float(heat.sum())
    energy = float((heat * gt).sum()) / total if total > 0 else 0.0
    return bool(gt_dilated[y, x]), energy


def thumb(image: np.ndarray, width: int = 700) -> np.ndarray:
    scale = width / image.shape[1]
    return cv2.resize(image, (width, max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def main() -> None:
    p = argparse.ArgumentParser(description="Grad-CAM görselleri ve pointing game")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--sets", nargs="+", default=["test"])
    p.add_argument("--sources", nargs="*", default=None, help="Yalnızca bu kaynaklar (varsayılan: hepsi)")
    p.add_argument("--max-per-source", type=int, default=30, help="Kaynak başına sahte görüntü (seed'li örneklem)")
    p.add_argument("--panels", type=int, default=6, help="Kaynak başına panel satırı")
    p.add_argument("--tolerance", type=int, default=15, help="Pointing game payı (orijinal görüntü pikseli)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/explain")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.splits, keep_default_na=False)
    for col in ("image_path", "mask_path"):
        frame[col] = frame[col].str.replace("\\", "/", regex=False)
    frame = frame[frame["split"].isin(args.sets) & (frame["label"].astype(int) == 1) & (frame["mask_path"] != "")]
    if args.sources:
        frame = frame[frame["source"].isin(args.sources)]
    frame = pd.concat([g.sample(min(len(g), args.max_per_source), random_state=args.seed)
                       for _, g in frame.groupby("source")]) if len(frame) else frame
    if frame.empty:
        raise SystemExit("Maskeli sahte görüntü bulunamadı (--sets / --sources kontrol edin).")

    model, config = load_model(args.checkpoint, args.device)
    cal = load_calibration_info(checkpoint=args.checkpoint)
    print(f"{len(frame)} görüntü | {cal.summary()} | cihaz {args.device}")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.tolerance + 1, 2 * args.tolerance + 1))

    rows, panels = [], {}
    start = time.time()
    for i, r in enumerate(frame.itertuples(index=False), 1):
        image = read_image_rgb(r.image_path)
        gt = read_mask(r.mask_path, image.shape[:2])
        if gt.shape != image.shape[:2]:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = (gt > 0).astype(np.uint8)
        if gt.sum() == 0:
            continue
        gt_dilated = cv2.dilate(gt, kernel) > 0
        prob, doc_logit = predict_raw(model, image, config, cal.pixel_temperature, args.device)
        cam = explain_cam(model, image, config)
        pix_hit, pix_energy = pointing(prob, gt, gt_dilated)
        cam_hit, cam_energy = pointing(cam, gt, gt_dilated)
        rows.append({"image_path": r.image_path, "source": r.source, "tamper_type": r.tamper_type,
                     "doc_prob": float(1 / (1 + np.exp(-doc_logit / cal.doc_temperature))),
                     "maske_orani": float(gt.mean()), "rastgele_beklenen": float(gt_dilated.mean()),
                     "piksel_isabet": pix_hit, "piksel_enerji": pix_energy,
                     "gradcam_isabet": cam_hit, "gradcam_enerji": cam_energy})
        bucket = panels.setdefault(r.source, [])
        if len(bucket) < args.panels:
            gt_view = image.copy()
            gt_view[gt > 0] = (0.4 * gt_view[gt > 0] + [150, 0, 0]).astype(np.uint8)
            bucket.append((Path(r.image_path).stem, [thumb(image), thumb(gt_view),
                           thumb(error_map(image, prob, gt, cal.pixel_threshold)), thumb(cam_overlay(image, cam))],
                           pix_hit, cam_hit))
        if i % 10 == 0:
            print(f"  {i}/{len(frame)} ({(time.time() - start) / i:.1f} sn/görüntü)")

    table = pd.DataFrame(rows)
    table.to_csv(out / "pointing_game.csv", index=False)
    summary = (table.groupby("source")
               .agg(n=("source", "size"), maske_orani=("maske_orani", "mean"),
                    rastgele_beklenen=("rastgele_beklenen", "mean"), piksel_isabet=("piksel_isabet", "mean"),
                    gradcam_isabet=("gradcam_isabet", "mean"), piksel_enerji=("piksel_enerji", "mean"),
                    gradcam_enerji=("gradcam_enerji", "mean"))
               .round(3).reset_index())
    summary.to_csv(out / "pointing_summary.csv", index=False)
    cols = list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in summary.itertuples(index=False)]
    (out / "pointing_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))

    titles = ["Görüntü", "Gerçek sahte bölge", "Piksel haritası (yeşil TP, kırmızı FP, mavi FN)", "Grad-CAM"]
    for source, items in panels.items():
        heights = [it[1][0].shape[0] / it[1][0].shape[1] for it in items]
        fig, axes = plt.subplots(len(items), 4, figsize=(16, sum(4 * h for h in heights) + 0.8),
                                 gridspec_kw={"height_ratios": heights}, squeeze=False, layout="constrained")
        for row, (stem, views, pix_hit, cam_hit) in enumerate(items):
            for col, view in enumerate(views):
                ax = axes[row, col]
                ax.imshow(view)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(titles[col], fontsize=10)
            axes[row, 0].set_ylabel(stem[-28:], fontsize=7)
            axes[row, 2].set_xlabel("isabet" if pix_hit else "ıska", fontsize=8)
            axes[row, 3].set_xlabel("isabet" if cam_hit else "ıska", fontsize=8)
        fig.suptitle(f"Açıklanabilirlik — {SOURCE_LABELS.get(source, source)}", fontsize=12)
        fig.savefig(out / f"panels_{source}.png", dpi=110)
        plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
