"""
Sunum / rapor grafikleri: ``evaluate.py`` çıktı klasörlerinden (``summary.json``, ``predictions_*.csv``,
``breakdown_*.csv``, ``reliability_*.csv``) karışıklık matrisi, ROC, domain shift, kanal ve sahtecilik türü
grafikleri ile metrik tablosu üretir. Model yeniden çalıştırılmaz.

Öğrenme eğrileri için ``tools/plot_history.py``, mimari maliyeti için ``tools/model_complexity.py``,
Grad-CAM için ``tools/explain_eval.py`` kullanılır.

Kullanım:
    python tools/make_figures.py --eval "v2=results/stageE_v2" --eval "v2=results/stageE_v2_human" \\
        --eval "v2=results/stageE_v2_aiforge" --out results/figures
    # v1 / v2 karşılaştırması (aynı test kümeleri):
    python tools/make_figures.py --eval "Stage E v1=results/common_stageE_v1" \\
        --eval "Stage E v2=results/common_stageE_v2" --eval "Stage E v1=results/stageE_human" \\
        --eval "Stage E v2=results/stageE_v2_human" --out results/figures_v1_v2

Aynı ada verilen birden fazla klasör tek model olarak birleştirilir (ör. iç test + insan testi). Çıktılar:

* ``metrics.csv`` / ``metrics.md`` — model × küme: accuracy, dengeli doğruluk, **macro F1**, precision, recall
  (TPR), specificity, FPR, AUC, piksel F1 (güven aralıklarıyla).
* ``confusion_<model>.png`` — her küme için 2×2 karışıklık matrisi (sayı + satır yüzdesi).
* ``roc_<model>.png`` ve (birden çok model varsa) ``roc_<küme>.png``.
* ``domain_shift.png`` — kümelere göre belge AUC ve piksel F1 (%95 güven aralığı çubuklarıyla).
* ``tamper_<model>.png`` — sahtecilik türüne göre tespit oranı.
* ``channel_<küme>.png`` — kanala göre tespit / yanlış alarm (ör. banka orijinali, Canva temiz).
* ``reliability_<model>.png`` — kalibrasyon (güvenilirlik) diyagramı.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import fuse_doc_score  # noqa: E402

#: Kategorik renkler sabit sırayla (dataviz referans paleti, açık tema); model/küme sayısı 8'i geçmez.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SET_LABELS = {"synthetic": "Sentetik", "real_forged": "Gerçek + otomatik sahte",
              "human_forged": "İnsan yapımı (Canva)", "aiforgedoc": "AIForge-Doc",
              "doctamper_TestingSet": "DocTamper Testing", "doctamper_FCD": "DocTamper FCD",
              "doctamper_SCD": "DocTamper SCD", "diffusion_forged": "Difüzyon"}
CHANNEL_LABELS = {"banka_orijinal": "Banka orijinali", "canva_temiz": "Canva temiz kopya",
                  "beyaz_katman": "Beyaz katman sahte", "metin_duzenleme": "Metin düzenleme sahte"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
                     "legend.frameon": False})


def set_label(key: str) -> str:
    split, _, source = key.partition("/")
    return SET_LABELS.get(source, source) + ("" if split == "test" else f" ({split})")


def wrap(text: str, width: int = 12) -> str:
    """Eksen etiketlerini kelime sınırından satırlara böler."""
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


def slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()


def load_runs(specs: list[str]) -> dict[str, dict]:
    """{model: {"sets": {küme: {...}}}} — aynı adlı klasörler birleştirilir."""
    runs: dict[str, dict] = defaultdict(lambda: {"sets": {}})
    for spec in specs:
        name, folder = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        folder = Path(folder)
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        temperature = float(summary.get("doc_temperature", summary.get("temperature", 1.0)))
        for key, metrics in summary["results"].items():
            split, source = key.split("/", 1)
            stem = f"{split}_{source}"
            entry = {"metrics": metrics, "temperature": temperature, "folder": folder}
            for kind in ("predictions", "breakdown", "reliability"):
                path = folder / f"{kind}_{stem}.csv"
                entry[kind] = pd.read_csv(path, keep_default_na=False) if path.exists() else None
            runs[name]["sets"][key] = entry
    return dict(runs)


def doc_scores(pred: pd.DataFrame, temperature: float, fused: bool = False) -> np.ndarray:
    """Belge skoru. Varsayılan ``evaluate.py``'nin AUC'siyle aynıdır (kalibre ``sigmoid(logit / T)``);
    ``fused`` → karar kuralındaki temiz harita baskılamalı skor (``predict.fuse_doc_score``)."""
    probs = 1.0 / (1.0 + np.exp(-pred["doc_logit"].astype(float).to_numpy() / temperature))
    if not fused:
        return probs
    return np.array([fuse_doc_score(float(p), float(m)) for p, m in zip(probs, pred["max_pixel"].astype(float))])


def decision_table(metrics: dict) -> dict:
    tp, fp, fn, tn = (float(metrics.get(f"decision_{k}", np.nan)) for k in ("tp", "fp", "fn", "tn"))
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else np.nan
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    tnr = tn / (tn + fp) if (tn + fp) else np.nan
    total = tp + fp + fn + tn
    return {"n": int(total) if total == total else None, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": (tp + tn) / total if total else np.nan,
            "dengeli_dogruluk": np.nanmean([tpr, tnr]) if not (np.isnan(tpr) and np.isnan(tnr)) else np.nan,
            "macro_f1": np.nanmean([f1_pos, f1_neg]) if not (np.isnan(f1_pos) and np.isnan(f1_neg)) else np.nan,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan, "recall_TPR": tpr, "specificity": tnr,
            "FPR": 1 - tnr if tnr == tnr else np.nan}


def fmt_ci(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    if value is None or value != value:
        return "—"
    lo, hi = metrics.get(f"{key}_ci_lo"), metrics.get(f"{key}_ci_hi")
    return f"{value:.3f}" + (f" [{lo:.2f}–{hi:.2f}]" if lo is not None and hi is not None and lo == lo else "")


def write_metrics(runs: dict, out: Path) -> None:
    rows = []
    for name, run in runs.items():
        for key, entry in run["sets"].items():
            m = entry["metrics"]
            row = {"model": name, "kume": set_label(key), **decision_table(m)}
            row.update(belge_auc=fmt_ci(m, "image_auc"), piksel_f1=fmt_ci(m, "pixel_f1"))
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    show = table.copy()
    for col in ("accuracy", "dengeli_dogruluk", "macro_f1", "precision", "recall_TPR", "specificity", "FPR"):
        show[col] = show[col].map(lambda v: "—" if v != v else f"{v:.3f}")
    for col in ("TP", "FP", "FN", "TN"):
        show[col] = show[col].map(lambda v: "—" if v != v else f"{int(v)}")
    cols = [str(c) for c in show.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in show.itertuples(index=False)]
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion(name: str, run: dict, out: Path) -> None:
    sets = [(k, e) for k, e in run["sets"].items() if e["metrics"].get("decision_tp") is not None]
    if not sets:
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 3.8), squeeze=False, layout="constrained")
    for idx, (ax, (key, entry)) in enumerate(zip(axes[0], sets)):
        d = decision_table(entry["metrics"])
        counts = np.array([[d["TN"], d["FP"]], [d["FN"], d["TP"]]])
        rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(counts[i, j])}\n%{rates[i, j] * 100:.1f}", ha="center", va="center",
                        color="white" if rates[i, j] > 0.6 else INK, fontsize=10)
        ax.set_xticks([0, 1], ["Orijinal", "Sahte"])
        ax.set_yticks([0, 1], ["Orijinal", "Sahte"] if idx == 0 else ["", ""])
        ax.set_xlabel("Tahmin")
        if idx == 0:
            ax.set_ylabel("Gerçek")
        ax.grid(False)
        ax.set_title(f"{set_label(key)}\nn={d['n']}", fontsize=10)
    fig.suptitle(f"Karışıklık matrisi — {name} (val'de seçilen eşik)", fontsize=11)
    fig.savefig(out / f"confusion_{slug(name)}.png")
    plt.close(fig)


def roc_points(entry: dict):
    pred = entry["predictions"]
    if pred is None or pred["label"].nunique() < 2:
        return None
    labels = pred["label"].astype(int).to_numpy()
    scores = doc_scores(pred, entry["temperature"])
    fpr, tpr, _ = roc_curve(labels, scores)
    return fpr, tpr, roc_auc_score(labels, scores)


def _roc_axes(title: str):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--", label="Rastgele (AUC 0,5)")
    ax.set_xlabel("Yanlış alarm oranı (FPR)")
    ax.set_ylabel("Tespit oranı (TPR)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title(title, fontsize=11)
    return fig, ax


def plot_rocs(runs: dict, out: Path) -> None:
    for name, run in runs.items():
        fig, ax = _roc_axes(f"ROC (belge skoru) — {name}")
        for i, (key, entry) in enumerate(run["sets"].items()):
            pts = roc_points(entry)
            if pts:
                ax.plot(pts[0], pts[1], color=SERIES[i % 8], linewidth=2,
                        label=f"{set_label(key)} (AUC {pts[2]:.3f})")
        ax.legend(loc="lower right", fontsize=8)
        fig.savefig(out / f"roc_{slug(name)}.png")
        plt.close(fig)
    if len(runs) < 2:
        return
    keys = sorted({k for r in runs.values() for k in r["sets"]})
    for key in keys:
        fig, ax = _roc_axes(f"ROC — {set_label(key)}")
        drawn = False
        for i, (name, run) in enumerate(runs.items()):
            pts = roc_points(run["sets"][key]) if key in run["sets"] else None
            if pts:
                ax.plot(pts[0], pts[1], color=SERIES[i % 8], linewidth=2, label=f"{name} (AUC {pts[2]:.3f})")
                drawn = True
        if drawn:
            ax.legend(loc="lower right", fontsize=8)
            fig.savefig(out / f"roc_{slug(key)}.png")
        plt.close(fig)


#: Domain shift grafiğinde kümeler eğitim dağılımından gerçek dünyaya doğru sıralanır.
SHIFT_ORDER = ["synthetic", "real_forged", "doctamper_TestingSet", "doctamper_FCD", "doctamper_SCD",
               "aiforgedoc", "diffusion_forged", "human_forged"]


def shift_rank(key: str) -> int:
    source = key.partition("/")[2]
    return SHIFT_ORDER.index(source) if source in SHIFT_ORDER else len(SHIFT_ORDER)


def plot_domain_shift(runs: dict, out: Path) -> None:
    keys = sorted(dict.fromkeys(k for r in runs.values() for k in r["sets"]), key=shift_rank)
    names = list(runs)
    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 2.4 * len(keys) * max(1, len(names)) ** 0.5), 4.6),
                             layout="constrained")
    width = 0.8 / len(names)
    for ax, metric, title in zip(axes, ("image_auc", "pixel_f1"), ("Belge AUC", "Piksel F1")):
        for i, name in enumerate(names):
            vals, lo, hi = [], [], []
            for key in keys:
                m = runs[name]["sets"].get(key, {}).get("metrics", {})
                v = m.get(metric, np.nan)
                v = np.nan if v is None else v
                vals.append(v)
                lo.append(v - m.get(f"{metric}_ci_lo", v) if v == v else 0)
                hi.append(m.get(f"{metric}_ci_hi", v) - v if v == v else 0)
            x = np.arange(len(keys)) + (i - (len(names) - 1) / 2) * width
            ax.bar(x, vals, width * 0.92, color=SERIES[i % 8], label=name, yerr=[lo, hi],
                   error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
            for xi, v, h in zip(x, vals, hi):
                if v == v:
                    ax.text(xi, v + h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
        if metric == "image_auc":
            ax.axhline(0.5, color=INK_2, linewidth=1, linestyle="--")
        ax.set_xticks(np.arange(len(keys)), [wrap(set_label(k)) for k in keys], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
    if len(names) > 1:
        axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Domain shift: test dağılımı gerçeğe yaklaştıkça başarım (%95 güven aralığı)", fontsize=11)
    fig.savefig(out / "domain_shift.png")
    plt.close(fig)


def plot_tamper(name: str, run: dict, out: Path) -> None:
    sets = [(k, e["breakdown"]) for k, e in run["sets"].items() if e["breakdown"] is not None]
    sets = [(k, b[(b["boyut"] == "sahtecilik_turu") & (b["deger"] != "orig")]) for k, b in sets]
    sets = [(k, b) for k, b in sets if len(b)]
    if not sets:
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 0.4 * max(len(b) for _, b in sets) + 1.5),
                             squeeze=False)
    for ax, (key, b) in zip(axes[0], sets):
        b = b.assign(tespit=pd.to_numeric(b["tespit_orani"], errors="coerce")).sort_values("tespit")
        ax.barh(b["deger"], b["tespit"], color=SERIES[0], height=0.6)
        for y, (v, n) in enumerate(zip(b["tespit"], b["n_sahte"])):
            ax.text(min(v + 0.02, 0.9), y, f"{v:.2f} (n={int(n)})", va="center", fontsize=8, color=INK_2)
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("Tespit oranı (TPR)")
        ax.set_title(set_label(key), fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Sahtecilik türüne göre tespit — {name}", fontsize=11)
    fig.savefig(out / f"tamper_{slug(name)}.png")
    plt.close(fig)


def plot_channels(runs: dict, out: Path) -> None:
    keys = list(dict.fromkeys(k for r in runs.values() for k in r["sets"]))
    for key in keys:
        frames = {}
        for name, run in runs.items():
            b = run["sets"].get(key, {}).get("breakdown")
            if b is not None and (b["boyut"] == "kanal").any():
                frames[name] = b[b["boyut"] == "kanal"]
        if not frames or max(len(f) for f in frames.values()) < 2:
            continue
        channels = list(dict.fromkeys(c for f in frames.values() for c in f["deger"]))
        fig, ax = plt.subplots(figsize=(1.6 * len(channels) + 2, 4))
        width = 0.8 / len(frames)
        for i, (name, f) in enumerate(frames.items()):
            f = f.set_index("deger")
            vals = []
            for c in channels:
                if c not in f.index:
                    vals.append(np.nan)
                    continue
                r = f.loc[c]
                is_orig = int(r["n_sahte"]) == 0
                vals.append(float(r["yanlis_alarm"] if is_orig else r["tespit_orani"]))
            x = np.arange(len(channels)) + (i - (len(frames) - 1) / 2) * width
            ax.bar(x, vals, width * 0.92, color=SERIES[i % 8], label=name)
            for xi, v in zip(x, vals):
                if v == v:
                    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=INK_2)
        labels = []
        for c in channels:
            any_frame = next(f for f in frames.values() if c in set(f["deger"]))
            is_orig = int(any_frame.set_index("deger").loc[c, "n_sahte"]) == 0
            labels.append(f"{CHANNEL_LABELS.get(c, c)}\n({'yanlış alarm' if is_orig else 'tespit'})")
        ax.set_xticks(np.arange(len(channels)), labels, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Oran")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Kanala göre sonuç — {set_label(key)}", fontsize=11)
        if len(frames) > 1:
            ax.legend(fontsize=8)
        fig.savefig(out / f"channel_{slug(key)}.png")
        plt.close(fig)


def plot_reliability(name: str, run: dict, out: Path) -> None:
    sets = [(k, e["reliability"], e["metrics"].get("ece")) for k, e in run["sets"].items()
            if e["reliability"] is not None and len(e["reliability"])]
    if not sets:
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--", label="Mükemmel kalibrasyon")
    for i, (key, rel, ece) in enumerate(sets):
        ax.plot(rel["mean_confidence"], rel["fraction_forged"], marker="o", markersize=5, linewidth=2,
                color=SERIES[i % 8], label=f"{set_label(key)} (ECE {ece:.3f})" if ece is not None else set_label(key))
    ax.set_xlabel("Ortalama tahmin edilen sahte olasılığı")
    ax.set_ylabel("Gerçekte sahte oranı")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Güvenilirlik diyagramı — {name}", fontsize=11)
    fig.savefig(out / f"reliability_{slug(name)}.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="evaluate.py çıktılarından sunum grafikleri")
    p.add_argument("--eval", action="append", required=True,
                   help="'Model adı=results/klasör' — aynı ad birden çok kez verilebilir (kümeler birleşir)")
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.eval)
    write_metrics(runs, out)
    for name, run in runs.items():
        plot_confusion(name, run, out)
        plot_tamper(name, run, out)
        plot_reliability(name, run, out)
    plot_rocs(runs, out)
    plot_domain_shift(runs, out)
    plot_channels(runs, out)
    print(f"{len(list(out.glob('*.png')))} grafik + metrics.csv/md -> {out}")


if __name__ == "__main__":
    main()
