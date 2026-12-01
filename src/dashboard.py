"""
``app.py`` → "📊 Model Başarımı ve Metrik Analizi" sekmesi.

Tüm grafikler gerçek değerlendirme çıktılarından çizilir; uydurma/örnek veri kullanılmaz:

* ``results/**/summary.json`` + ``summary.csv`` + ``breakdown_*.csv`` — ``evaluate.py`` çıktıları (val'de
  seçilen eşikle test/OOD kararları ve sahtecilik türü / kurum / kanal kırılımı). Sekmenin en üstünde.
* ``results/**/meta.json`` + ``per_image.csv`` — ``benchmark.py`` çıktıları (görsel başına skorlar, piksel
  sayımları, piksel örneklemi, JPEG dayanıklılığı, opsiyonel OCR).

**Model eşleştirme:** her sonuç klasörü hangi checkpoint ile üretildiğini kaydeder (``summary.json`` /
``meta.json`` → ``checkpoint``). Sekme, kenar çubuğunda **seçili modelin** sonuçlarını otomatik açar; yoksa
mevcut klasörlerden seçtirir ve her bölümün başında hangi modele ait olduğunu yazar. Sonuçlar deneysel /
güvenilmez bir modele aitse (``src/model_registry.py``) kırmızı uyarı gösterilir. Böylece farklı modellerin
sonuçları aynı sekmede fark edilmeden karışmaz.
* ``runs/**/history.csv``, ``checkpoints/**/history.csv`` — ``train.py``'nin epoch günlükleri; CSV yoksa
  checkpoint içindeki ``history`` anahtarı (``src.models.load_history``).
* Checkpoint içindeki son epoch metrikleri ve benchmark'ın kullandığı ``splits`` dosyası (``meta.json`` →
  ``splits``; alt kümeler ``source`` sütunundan) — veri seti dağılımı. Eski benchmark çıktılarında
  ``checkpoints/synthetic/splits.csv`` + ``data/4_synthetic_tr_en/metadata.csv`` kullanılır (varsa).

Kalibrasyon: kararlar seçili modelin ayrı belge / piksel kalibrasyonuyla verilir (``predict.Calibration``);
val'de öğrenilmemiş kalibrasyonlar "kalibre edilmemiş" olarak işaretlenir.

Bir kaynak yoksa ilgili grafik yerine onu üretecek komut gösterilir.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predict import CLEAN_PIXEL_LIMIT, DOC_WEIGHT, MIN_REGION_FRACTION, Calibration
from src.metrics import expected_calibration_error, fit_temperature, roc_auc, sigmoid
from src.model_registry import (DEFAULT_CHECKPOINT, EXPERIMENTAL, KNOWN_MODELS, RECOMMENDED, calibration_label,
                                describe)

# plotly express, tek bir ``color`` sütunuyla gruplarken pandas'ın ``get_group`` çağrısını uzunluk-1 listeyle
# yapıyor (pandas ≥ 2.2 FutureWarning). Uyarı bu modüldeki kodu değil plotly'nin iç kodunu ilgilendirir.
warnings.filterwarnings("ignore", message=r"When grouping with a length-1 list-like", category=FutureWarning)

RESULTS_ROOT = Path("results")
#: Bu sayının altında sahte örnek içeren kırılım satırları "küçük örneklem" diye işaretlenir.
SMALL_SAMPLE = 10
HISTORY_GLOBS = ("runs/**/history.csv", "checkpoints/**/history.csv")
#: CSV'si olmayan çalışmalarda geçmiş checkpoint'in ``history`` anahtarından okunur.
HISTORY_CHECKPOINT_GLOBS = ("checkpoints/**/best.pth", "runs/**/best.pth")
#: Yalnızca eski (``benchmark.py --legacy-sets``) çıktılar için veri seti dağılımı kaynağı.
LEGACY_SYN_META = Path("data/4_synthetic_tr_en/metadata.csv")
LEGACY_STAGEB_SPLITS = Path("checkpoints/synthetic/splits.csv")

# Kategorik sıra sabittir (referans palet, ışık modu): 1 mavi, 2 turuncu, 3 su yeşili, 4 sarı
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
MUTED = "#8a8984"
LABEL_NAMES = {0: "Orijinal", 1: "Sahte"}
LABEL_COLORS = {"Orijinal": SERIES[0], "Sahte": SERIES[1]}
#: Alt küme adları: yeni protokolde ``source`` sütunu (``benchmark.py --splits``), eskide sabit kümeler.
SUBSET_NAMES = {"real_forged": "Gerçek tabanlı sahte (test)", "synthetic": "Sentetik v4 (test)",
                "human_forged": "Gönüllü sahtecilik", "diffusion_forged": "Difüzyon sahteciliği",
                "aiforgedoc": "AIForge-Doc (OOD)", "sroie2019": "SROIE2019 (OOD)",
                "synthetic_test": "Sentetik test (eski)", "synthetic_unseen": "Sentetik (görülmemiş, eski)",
                "aiforgedoc_ood": "AIForge-Doc (OOD, eski)"}


def subset_colors(names) -> dict[str, str]:
    """Mevcut alt kümelere sabit sırayla renk (4'ten fazlası gri tonlara düşer)."""
    names = list(dict.fromkeys(names))
    return {n: (SERIES[i] if i < len(SERIES) else MUTED) for i, n in enumerate(names)}
SEQUENTIAL = "Blues"
DIVERGING = [[0.0, SERIES[1]], [0.5, "#d9d8d3"], [1.0, SERIES[0]]]


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------

def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_results(directory: str, stamp: float) -> Optional[dict]:
    """``benchmark.py`` çıktıları; ``stamp`` dosya değişince önbelleği geçersiz kılar."""
    d = Path(directory)
    if not (d / "per_image.csv").exists():
        return None
    counts = np.load(d / "pixel_counts.npz")
    samples = np.load(d / "pixel_samples.npz")
    out = {
        "per_image": pd.read_csv(d / "per_image.csv"),
        "counts": counts["counts"], "thresholds": counts["thresholds"],
        # Eski çıktılarda yok: ``decisions`` bu durumda maks. piksel kuralına düşer
        "max_region": counts["max_region"] if "max_region" in counts.files else None,
        "px_prob": samples["prob"].astype(np.float32), "px_label": samples["label"], "px_image": samples["image"],
        "meta": json.loads((d / "meta.json").read_text(encoding="utf-8")),
        "robust": pd.read_csv(d / "robustness.csv") if (d / "robustness.csv").exists() else None,
    }
    return out


@st.cache_data(show_spinner=False)
def load_evaluation(directory: str, stamp: float) -> Optional[dict]:
    """``evaluate.py`` çıktıları (özet + kırılımlar); ``stamp`` dosya değişince önbelleği geçersiz kılar."""
    d = Path(directory)
    if not (d / "summary.csv").exists():
        return None
    meta = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else {}
    return {
        "summary": pd.read_csv(d / "summary.csv", index_col=0),
        "meta": meta,
        "breakdowns": {p.stem.removeprefix("breakdown_"): pd.read_csv(p) for p in sorted(d.glob("breakdown_*.csv"))},
    }


@st.cache_data(show_spinner=False)
def load_checkpoint_metrics(paths: tuple[str, ...]) -> pd.DataFrame:
    """Checkpoint'lerdeki son epoch metrikleri; sütun adı modelin kayıttaki etiketi (dosya adı değil:
    birden fazla ``best.pth`` aynı sütunun üzerine yazılırdı)."""
    import torch

    rows = {}
    for p in paths:
        if Path(p).exists():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            rows[describe(p).label] = {"epoch": ckpt.get("epoch"), **ckpt.get("metrics", {})}
    return pd.DataFrame(rows)


def _checkpoint_of(meta_path: Path) -> Optional[str]:
    try:
        ckpt = json.loads(meta_path.read_text(encoding="utf-8")).get("checkpoint")
    except (OSError, ValueError):
        return None
    return Path(ckpt).as_posix() if ckpt else None


@st.cache_data(show_spinner=False)
def find_result_dirs(kind: str, stamp: float) -> dict[str, Optional[str]]:
    """``kind`` = "evaluate" (summary.json) ya da "benchmark" (meta.json + per_image.csv): {klasör: checkpoint}."""
    marker = "summary.json" if kind == "evaluate" else "meta.json"
    out = {}
    for meta in sorted(RESULTS_ROOT.rglob(marker)):
        if kind == "benchmark" and not (meta.parent / "per_image.csv").exists():
            continue
        if kind == "evaluate" and not (meta.parent / "summary.csv").exists():
            continue
        out[meta.parent.as_posix()] = _checkpoint_of(meta)
    return out


def _model_label(ckpt: Optional[str]) -> str:
    return describe(ckpt).label if ckpt else "model bilgisi yok (eski çıktı)"


def _has_test_results(directory: str) -> bool:
    """Klasörün özeti test kümesi içeriyor mu? (yalnızca OOD denemeleri varsayılan olarak açılmasın)"""
    try:
        return pd.read_csv(Path(directory) / "summary.csv", index_col=0).index.astype(str).str.startswith("test/").any()
    except (OSError, ValueError):
        return False


def pick_result_dir(kind: str, selected_ckpt: Optional[str], title: str, dev_mode: bool = False) -> Optional[Path]:
    """Seçili modelin sonuç klasörünü seçer (test sonucu içeren, en yeni olan önce).

    Geliştirici modu kapalıyken yalnızca seçili modele ait klasörler listelenir; eski ve deneysel modellerin
    sonuçları gösterilmez. Geliştirici modunda diğer klasörler de seçilebilir ve uyarıyla gösterilir.
    """
    dirs = find_result_dirs(kind, max((_mtime(p) for p in RESULTS_ROOT.rglob("*.json")), default=0.0))
    selected = Path(selected_ckpt).as_posix() if selected_ckpt else None
    matching = [d for d, c in dirs.items() if c == selected]
    if kind == "evaluate":
        matching.sort(key=lambda d: (_has_test_results(d), _mtime(Path(d) / "summary.json")), reverse=True)
    else:
        matching.sort(key=lambda d: _mtime(Path(d) / "meta.json"), reverse=True)
    options = matching + ([d for d in dirs if d not in matching] if dev_mode else [])
    if not options:
        return None
    choice = st.selectbox(f"{title} — sonuç klasörü", options,
                          format_func=lambda d: f"{d}  ·  {_model_label(dirs[d])}", key=f"dir_{kind}")
    ckpt = dirs[choice]
    info = describe(ckpt) if ckpt else None
    if info is not None and info.status == EXPERIMENTAL:
        st.error(f"⛔ Bu bölümdeki sonuçlar **{info.label}** modeline aittir. {info.note} "
                 "Bu grafikler projenin önerilen modelini (Stage E) temsil etmez.")
    elif selected and ckpt != selected:
        st.warning(f"Bu bölüm **{_model_label(ckpt)}** sonuçlarını gösteriyor; kenar çubuğunda seçili model "
                   f"**{_model_label(selected)}**. Seçili model için: `python {'evaluate.py' if kind == 'evaluate' else 'benchmark.py'} "
                   f"--checkpoint {selected} ...`")
    else:
        st.caption(f"Model: **{_model_label(ckpt)}** (`{ckpt}`)")
    return Path(choice)


def find_histories() -> list[Path]:
    """``history.csv`` dosyaları + CSV'si olmayan klasörlerdeki ``best.pth`` (geçmiş checkpoint içinde olabilir)."""
    csvs = {p for g in HISTORY_GLOBS for p in Path(".").glob(g)}
    folders = {p.parent for p in csvs}
    ckpts = {p for g in HISTORY_CHECKPOINT_GLOBS for p in Path(".").glob(g) if p.parent not in folders}
    return sorted(csvs | ckpts)


@st.cache_data(show_spinner="Eğitim geçmişi okunuyor...")
def load_history_cached(path: str, stamp: float) -> Optional[pd.DataFrame]:
    from src.models import load_history

    try:
        return load_history(path)
    except Exception:  # Bozuk/eksik checkpoint
        return None


# ---------------------------------------------------------------------------
# Metrik yardımcıları
# ---------------------------------------------------------------------------

def doc_scores(df: pd.DataFrame, temperature: float) -> pd.Series:
    """``app.py`` ile aynı belge skoru: sigmoid(logit/T), piksel haritası temizse birleştirilir."""
    p = sigmoid(df["doc_logit"].to_numpy() / temperature)
    fused = np.where(df["max_pixel"] < CLEAN_PIXEL_LIMIT, DOC_WEIGHT * p + (1 - DOC_WEIGHT) * df["max_pixel"], p)
    return pd.Series(fused, index=df.index)


def region_at(res: dict, sel: np.ndarray, ti: int) -> Optional[np.ndarray]:
    """Seçili görsellerin ``thresholds[ti]`` eşiğindeki en büyük bölge oranı (eski çıktılarda None)."""
    return None if res["max_region"] is None else res["max_region"][sel, ti]


def decisions(score: pd.Series, max_pixel: pd.Series, region: Optional[np.ndarray], threshold: float,
              pixel_threshold: Optional[float] = None) -> pd.Series:
    """``predict.is_forged`` kuralının vektörel hâli (``threshold`` = belge eşiği).

    ``region``: piksel eşiğini geçen en büyük bağlantılı bölgenin sayfa oranı (``benchmark.py`` → ``max_region``).
    Eşik ızgarası 0.05 adımlıdır; ızgara dışı eşiklerde en yakın ızgara eşiğinin bölge oranı kullanılır.
    ``None`` ise (eski çıktılar) piksel koşulu eski ``max_pixel >= piksel eşiği`` kuralına düşer.
    """
    pixel_threshold = threshold if pixel_threshold is None else pixel_threshold
    hybrid = (score >= threshold) & (max_pixel >= CLEAN_PIXEL_LIMIT)
    pixel = max_pixel >= pixel_threshold if region is None else np.asarray(region) >= MIN_REGION_FRACTION
    return hybrid | pixel


def f1_iou(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, scores)
    return fpr, tpr


def pr_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    precision, recall, _ = precision_recall_curve(labels, scores)
    return recall, precision, float(average_precision_score(labels, scores))


def _layout(fig: go.Figure, title: str, x: str, y: str, height: int = 360) -> go.Figure:
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=height + 60,
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0, title_text=""))
    return fig


def _line(fig: go.Figure, x, y, name: str, color: str, dash: Optional[str] = None, hover: str = "") -> None:
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2, dash=dash),
                             hovertemplate=hover or f"{name}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<extra></extra>"))


def _diagonal(fig: go.Figure) -> None:
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Rastgele / ideal",
                             line=dict(color=MUTED, width=1, dash="dot"), hoverinfo="skip"))


def _show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


def _heatmap(z: np.ndarray, x: list[str], y: list[str], text: np.ndarray, title: str, colorscale,
             zmin=None, zmax=None, zmid=None, hover: str = "%{y} → %{x}<br>%{text}<extra></extra>") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, text=text, colorscale=colorscale, zmin=zmin, zmax=zmax, zmid=zmid,
                               hovertemplate=hover, xgap=2, ygap=2))
    # Hücre metni anotasyonla yazılır: texttemplate, metindeki "%" karakterlerini biçim belirteci sanıp bozar.
    lo = np.nanmin(z) if zmin is None else zmin
    hi = np.nanmax(z) if zmax is None else zmax
    for i, row_name in enumerate(y):
        for j, col_name in enumerate(x):
            strength = abs(z[i, j]) if zmid is not None else (z[i, j] - lo) / max(hi - lo, 1e-9)
            fig.add_annotation(x=col_name, y=row_name, text=str(text[i, j]), showarrow=False,
                               font=dict(color="#ffffff" if strength > 0.55 else "#0b0b0b", size=12))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, "", "", height=340)


# ---------------------------------------------------------------------------
# Bölümler
# ---------------------------------------------------------------------------

def section_evaluation(ev: dict, directory: Path) -> None:
    """``evaluate.py`` özeti: küme başına uygulama kararının başarımı ve kırılım tabloları."""
    meta, summary = ev["meta"], ev["summary"]
    if meta:
        def num(key: str, fallback: str = "") -> float:
            value = meta.get(key, meta.get(fallback) if fallback else None)
            return float("nan") if value is None else float(value)

        calibrated = meta.get("calibrated")
        status = "" if calibrated is None else (" · **kalibre**" if calibrated else " · **kalibre edilmemiş**")
        st.caption(f"Kaynak: `{directory.as_posix()}/summary.csv` · belge T={num('doc_temperature', 'temperature'):.3f}, "
                   f"eşik={num('doc_threshold', 'threshold'):.2f} · piksel T={num('pixel_temperature', 'temperature'):.3f}, "
                   f"eşik={num('pixel_threshold', 'threshold'):.2f} (val'de hedef FPR ≤ {num('target_fpr'):.2f}; "
                   f"val FPR={num('val_fpr'):.3f}, TPR={num('val_tpr'):.3f}){status}. Kararlar uygulamadaki "
                   "`is_forged` kuralıdır; yan paneldeki ayarlar bu bölümü değiştirmez.")
    for key, row in summary.iterrows():
        st.markdown(f"**{key}**")
        k = st.columns(5)
        k[0].metric("Görsel (sahte / orijinal)",
                    f"{int(row['n_images'])} ({int(row['n_forged'])} / {int(row['n_images'] - row['n_forged'])})")
        k[1].metric("Belge AUC", f"{row['image_auc']:.3f}" if pd.notna(row.get("image_auc")) else "—")
        k[2].metric("Tespit oranı (TPR)", f"%{row['decision_tpr'] * 100:.1f}" if pd.notna(row.get("decision_tpr")) else "—")
        k[3].metric("Yanlış alarm (FPR)", f"%{row['decision_fpr'] * 100:.1f}" if pd.notna(row.get("decision_fpr")) else "—")
        k[4].metric("Piksel F1", f"{row['pixel_f1']:.3f}")

    if not ev["breakdowns"]:
        st.info(f"Sahtecilik türü kırılımı yok. Üretmek için:\n\n```\npython evaluate.py --breakdown-only --out "
                f"{directory.as_posix()}\n```")
        return
    c1, c2 = st.columns(2)
    key = c1.selectbox("Kırılım kümesi", list(ev["breakdowns"]), key="bd_set")
    table = ev["breakdowns"][key]
    dim = c2.selectbox("Boyut", list(table["boyut"].unique()), key="bd_dim")
    view = table[table["boyut"] == dim].drop(columns="boyut").copy()
    view["örneklem"] = np.where(view["n_sahte"].between(1, SMALL_SAMPLE - 1), "küçük", "")
    st.dataframe(view, hide_index=True, use_container_width=True, column_config={
        "deger": st.column_config.TextColumn(dim),
        "tespit_orani": st.column_config.ProgressColumn("Tespit oranı", min_value=0.0, max_value=1.0, format="%.2f"),
        "yanlis_alarm": st.column_config.ProgressColumn("Yanlış alarm", min_value=0.0, max_value=1.0, format="%.2f"),
        "auc": st.column_config.NumberColumn("AUC", format="%.3f"),
        "ort_belge_olasiligi": st.column_config.NumberColumn("Ort. belge olasılığı", format="%.3f"),
    })
    weak = view[(view["n_sahte"] >= 1) & (view["tespit_orani"] < 0.5)]
    if not weak.empty:
        st.warning("Kör nokta (tespit oranı < %50): " + ", ".join(
            f"{r.deger} (%{r.tespit_orani * 100:.0f}, n={r.n_sahte})" for r in weak.itertuples()))
    st.caption(f"n_sahte < {SMALL_SAMPLE} olan satırlar 'küçük örneklem'dir; oranlar büyük belirsizlik taşır.")


def _no_results(selected_ckpt: Optional[str]) -> None:
    ckpt = selected_ckpt or DEFAULT_CHECKPOINT
    st.info("Benchmark sonucu bulunamadı. Grafikleri üretmek için:\n\n"
            f"```\npython benchmark.py --checkpoint {ckpt} --ocr      # ~15 dk (CPU)\n```")


def section_performance(df: pd.DataFrame, res: dict, sel: np.ndarray, cal: Calibration) -> None:
    threshold, temperature = cal.pixel_threshold, cal.doc_temperature
    st.markdown("### A. Model Performansı ve Kalibrasyon")
    y = df["label"].to_numpy()
    score = df["doc_score"].to_numpy()
    px_mask = np.isin(res["px_image"], sel)
    px_p, px_y = res["px_prob"][px_mask], res["px_label"][px_mask]
    has_px_pos = px_y.any() and not px_y.all()

    # 1. ROC ve PR -----------------------------------------------------------------------
    c1, c2 = st.columns(2)
    fig = go.Figure()
    if len(np.unique(y)) == 2:
        fpr, tpr = roc_points(score, y)
        _line(fig, fpr, tpr, f"Belge (AUC={roc_auc(score, y):.3f})", SERIES[0])
    if has_px_pos:
        fpr, tpr = roc_points(px_p, px_y)
        _line(fig, fpr, tpr, f"Piksel (AUC={roc_auc(px_p, px_y):.3f})", SERIES[1])
    _diagonal(fig)
    with c1:
        _show(_layout(fig, "1a · ROC eğrisi", "Yanlış pozitif oranı", "Doğru pozitif oranı"))
    fig = go.Figure()
    if len(np.unique(y)) == 2:
        r, p, ap = pr_points(score, y)
        _line(fig, r, p, f"Belge (AP={ap:.3f})", SERIES[0])
        fig.add_hline(y=y.mean(), line=dict(color=SERIES[0], width=1, dash="dot"))
    if has_px_pos:
        r, p, ap = pr_points(px_p, px_y)
        _line(fig, r, p, f"Piksel (AP={ap:.3f})", SERIES[1])
        fig.add_hline(y=px_y.mean(), line=dict(color=SERIES[1], width=1, dash="dot"))
    with c2:
        _show(_layout(fig, "1b · Precision-Recall eğrisi", "Recall", "Precision"))
    st.caption(f"Piksel eğrileri, görsel başına düzgün rastgele örneklenen {len(px_p):,} piksel üzerinden "
               "(noktalı yatay çizgiler: rastgele sınıflandırıcının PR düzeyi = pozitif oranı).")

    # 2. Eşik ayarı ------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    thr = res["thresholds"]
    counts = res["counts"][sel].sum(axis=0)  # (T, 4)
    pf1, piou = f1_iou(counts[:, 0], counts[:, 1], counts[:, 2])
    doc_f1 = []
    for i, t in enumerate(thr):
        pred = decisions(df["doc_score"], df["max_pixel"], region_at(res, sel, i), cal.doc_threshold, t).to_numpy()
        tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
        doc_f1.append(f1_iou(tp, fp, fn)[0])
    fig = go.Figure()
    _line(fig, thr, pf1, "Piksel F1", SERIES[0])
    _line(fig, thr, piou, "Piksel IoU", SERIES[1])
    _line(fig, thr, doc_f1, "Belge F1 (karar kuralı)", SERIES[2])
    fig.add_vline(x=threshold, line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_annotation(x=threshold, y=0.97, yref="paper", text=f"seçili piksel eşiği {threshold:.2f}", showarrow=False,
                       xanchor="left", xshift=4, font=dict(size=11))
    if np.isfinite(pf1).any():
        best = thr[int(np.nanargmax(pf1))]
        fig.add_vline(x=best, line=dict(color=SERIES[0], width=1, dash="dot"))
        fig.add_annotation(x=best, y=0.87, yref="paper", text=f"en iyi piksel F1 @ {best:.2f}", showarrow=False,
                           xanchor="left", xshift=4, font=dict(size=11))
    fig.update_yaxes(range=[0, 1])
    with c1:
        _show(_layout(fig, f"2 · Piksel eşiği ayarı: F1 / IoU (belge eşiği {cal.doc_threshold:.2f} sabit)",
                      "Piksel eşiği", "Skor"))

    # 3. Kalibrasyon -----------------------------------------------------------------------
    logits = df["doc_logit"].to_numpy()
    temps = {"T = 1.0 (kalibrasyonsuz)": 1.0}
    if not any(np.isclose(temperature, v) for v in temps.values()):
        temps[f"T = {temperature:.3f} (seçili)"] = temperature
    fitted = fit_temperature(logits, y) if len(np.unique(y)) == 2 else None
    if fitted is not None:
        temps[f"T = {fitted:.3f} (bu kümede uydurulmuş*)"] = fitted
    fig = go.Figure()
    _diagonal(fig)
    for (name, t), color in zip(temps.items(), SERIES):
        probs = sigmoid(logits / t)
        ece, table = expected_calibration_error(probs, y, n_bins=10)
        table = table[table["count"] > 0]
        fig.add_trace(go.Scatter(x=table["mean_confidence"], y=table["fraction_forged"], name=f"{name} · ECE={ece:.3f}",
                                 mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=8),
                                 customdata=table["count"],
                                 hovertemplate="güven=%{x:.2f}<br>sahte oranı=%{y:.2f}<br>n=%{customdata}<extra></extra>"))
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    with c2:
        _show(_layout(fig, "3 · Kalibrasyon (reliability) eğrisi — belge skoru", "Ortalama güven",
                      "Gerçek sahte oranı"))
    st.caption("*Uydurulmuş sıcaklık aynı küme üzerinde hem öğrenilip hem ölçüldüğü için iyimserdir; "
               "üretimde validasyon kümesinden `evaluate.py` ile öğrenin. Sıcaklık sıralamayı değiştirmez "
               "(ROC/AUC aynı kalır), yalnızca olasılıkların güvenilirliğini etkiler.")

    # 4. Skor dağılımı ---------------------------------------------------------------------
    long = pd.concat([
        pd.DataFrame({"Skor": df["doc_score"], "Sınıf": df["label"].map(LABEL_NAMES), "Ölçüt": "Belge skoru"}),
        pd.DataFrame({"Skor": df["max_pixel"], "Sınıf": df["label"].map(LABEL_NAMES), "Ölçüt": "Maks. piksel"}),
    ])
    fig = px.violin(long, x="Ölçüt", y="Skor", color="Sınıf", box=True, points="all", color_discrete_map=LABEL_COLORS,
                    category_orders={"Sınıf": ["Orijinal", "Sahte"]})
    fig.add_hline(y=cal.doc_threshold, line=dict(color=MUTED, width=1, dash="dash"),
                  annotation_text=f"belge eşiği {cal.doc_threshold:.2f}")
    fig.update_traces(marker=dict(size=8), line=dict(width=2))
    _show(_layout(fig, "4 · Orijinal ve sahte belgelerin skor dağılımı", "", "Olasılık", height=400))


def section_matrices(df: pd.DataFrame, res: dict, sel: np.ndarray, cal: Calibration) -> None:
    st.markdown("### B. Karar Matrisleri ve Korelasyonlar")
    threshold = cal.pixel_threshold
    y = df["label"].to_numpy()
    c1, c2 = st.columns(2)

    # 5a. Belge düzeyi karmaşıklık matrisi -------------------------------------------------
    ti = int(np.argmin(np.abs(res["thresholds"] - threshold)))
    pred = decisions(df["doc_score"], df["max_pixel"], region_at(res, sel, ti), cal.doc_threshold, threshold).to_numpy()
    cm = np.array([[((y == a) & (pred == b)).sum() for b in (0, 1)] for a in (0, 1)])
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    text = np.array([[f"{cm[i, j]}<br>(%{pct[i, j] * 100:.0f})" for j in range(2)] for i in range(2)])
    with c1:
        _show(_heatmap(pct, ["Tahmin: Orijinal", "Tahmin: Sahte"], ["Gerçek: Orijinal", "Gerçek: Sahte"], text,
                       f"5a · Belge düzeyi karmaşıklık matrisi (karar kuralı, belge {cal.doc_threshold:.2f} / "
                       f"piksel {threshold:.2f})", SEQUENTIAL, 0, 1))

    # 5b. Piksel düzeyi --------------------------------------------------------------------
    tp, fp, fn, tn = res["counts"][sel, ti].sum(axis=0)
    cm = np.array([[tn, fp], [fn, tp]], dtype=float)
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    text = np.array([[f"{int(cm[i, j]):,}<br>(%{pct[i, j] * 100:.2f})" for j in range(2)] for i in range(2)])
    with c2:
        _show(_heatmap(pct, ["Tahmin: Temiz", "Tahmin: Sahte"], ["Gerçek: Temiz", "Gerçek: Sahte"], text,
                       f"5b · Piksel düzeyi karmaşıklık matrisi (eşik {res['thresholds'][ti]:.2f})", SEQUENTIAL, 0, 1))
    st.caption("Renk satır yüzdesidir (her gerçek sınıf kendi içinde %100); hücrelerde sayı ve satır yüzdesi.")

    # 6. Korelasyon ------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    cols = {"doc_score": "Belge skoru", "max_pixel": "Maks. piksel", "pred_area": "Tahmini sahte alan",
            "gt_ratio": "Gerçek sahte alan", "megapixels": "Çözünürlük (MP)", "jpeg_quality": "JPEG kalitesi",
            "infer_s": "Çıkarım süresi", "label": "Etiket (sahte=1)"}
    usable = [c for c in cols if c in df and df[c].nunique() > 1]
    corr = df[usable].corr(method="spearman").to_numpy()
    names = [cols[c] for c in usable]
    with c1:
        _show(_heatmap(corr, names, names, np.round(corr, 2).astype(str), "6 · Metrik korelasyon matrisi (Spearman ρ)",
                       DIVERGING, -1, 1, 0, hover="%{y} × %{x}<br>ρ = %{z:.2f}<extra></extra>"))
    dropped = [cols[c] for c in cols if c not in usable]
    if dropped:
        st.caption(f"Sabit olduğu için çıkarılan değişkenler: {', '.join(dropped)}.")

    # 7. OCR -----------------------------------------------------------------------------
    with c2:
        if "ocr_fail" in df:
            ocr = df[df["ocr_evidence"].astype(bool)]
            flag = (ocr["ocr_fail"] > 0).to_numpy()
            yy = ocr["label"].to_numpy()
            cm = np.array([[((yy == a) & (flag == b)).sum() for b in (False, True)] for a in (0, 1)])
            pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            text = np.array([[f"{cm[i, j]}<br>(%{pct[i, j] * 100:.0f})" for j in range(2)] for i in range(2)])
            _show(_heatmap(pct, ["Kurallar geçti", "Kural ihlali"], ["Gerçek: Orijinal", "Gerçek: Sahte"], text,
                           "7 · OCR kural motoru karmaşıklık matrisi", SEQUENTIAL, 0, 1))
            st.caption(f"Doğrulanabilir alan (IBAN/TCKN/Matrah-KDV-Toplam) bulunan {len(ocr)} / {len(df)} belge. "
                       "Karakter/kelime düzeyinde OCR karışıklık matrisi için referans (ground-truth) metin "
                       "gerekir; veri setinde bulunmadığından belge düzeyi kural kararı gösterilir.")
            by_type = ocr.assign(ihlal=flag).groupby("tamper_type")["ihlal"].agg(["mean", "size"]).reset_index()
            st.dataframe(by_type.rename(columns={"tamper_type": "Tahrifat türü", "mean": "İhlal oranı", "size": "n"}),
                         hide_index=True, use_container_width=True)
        else:
            st.info("7 · OCR karmaşıklık matrisi için değerlendirmeyi OCR ile çalıştırın: `python benchmark.py --ocr`")


def section_robustness(res: dict, sel_paths: set[str], temperature: float, selected_ckpt: Optional[str] = None,
                       dev_mode: bool = False) -> None:
    st.markdown("### C. Dayanıklılık ve Eğitim Dinamikleri")
    c1, c2 = st.columns(2)

    # 8. JPEG dayanıklılığı ----------------------------------------------------------------
    rob = res["robust"]
    with c1:
        if rob is not None and len(rob):
            rob = rob[rob["image_path"].isin(sel_paths)]
            # Yeni çıktılarda "kanal" sütunu: jpeg (Q eğrisi) ve whatsapp (tek nokta); eskide yalnız JPEG.
            channel = rob["kanal"] if "kanal" in rob else pd.Series("jpeg", index=rob.index)
            wa = rob[channel == "whatsapp"]
            rob = rob[channel == "jpeg"]
            g = rob.groupby("quality")
            f1, iou = f1_iou(g["tp"].sum(), g["fp"].sum(), g["fn"].sum())
            q = g.size().index.to_numpy()
            auc = np.array([roc_auc(d["doc_logit"].to_numpy(), d["label"].to_numpy()) if d["label"].nunique() == 2
                            else np.nan for _, d in g])
            fig = go.Figure()
            _line(fig, q, f1, "Piksel F1", SERIES[0])
            _line(fig, q, iou, "Piksel IoU", SERIES[1])
            _line(fig, q, auc, "Belge AUC (ham logit)", SERIES[2])
            fig.update_traces(mode="lines+markers", marker=dict(size=8))
            fig.update_xaxes(autorange="reversed", dtick=10)
            fig.update_yaxes(range=[0, 1])
            _show(_layout(fig, f"8 · JPEG sıkıştırma dayanıklılığı (piksel eşiği {res['meta']['robustness_threshold']:.2f})",
                          "JPEG kalite faktörü (Q)", "Skor"))
            text = f"{rob['image_path'].nunique()} görsellik alt küme her Q değerinde yeniden sıkıştırıldı."
            if len(wa):
                wf1, _ = f1_iou(wa["tp"].sum(), wa["fp"].sum(), wa["fn"].sum())
                wauc = roc_auc(wa["doc_logit"].to_numpy(), wa["label"].to_numpy()) if wa["label"].nunique() == 2 \
                    else float("nan")
                text += (f" WhatsApp benzetimi (uzun kenar ≤ 1600 + JPEG q75): piksel F1 {wf1:.3f}, "
                         f"belge AUC {wauc:.3f}.")
            st.caption(text)
        else:
            st.info("Dayanıklılık sonucu yok (`robustness.csv`).")

    # 9–10. Eğitim geçmişi ------------------------------------------------------------------
    histories = find_histories()
    if not dev_mode:  # Yalnızca seçili modelin (geçmişi gerçekten bulunan) eğitimi
        folder = Path(selected_ckpt).parent if selected_ckpt else None
        histories = [p for p in histories if p.parent == folder and load_history_cached(str(p), _mtime(p)) is not None]
    with c2:
        if histories:
            path = st.selectbox("Eğitim geçmişi", histories, format_func=lambda p: p.as_posix())
            hist = load_history_cached(str(path), _mtime(path))
            if hist is None:
                st.info(f"`{path.as_posix()}` epoch geçmişi içermiyor (eski checkpoint; `history` anahtarı yok).")
                hist = pd.DataFrame(columns=["epoch"])
            fig = go.Figure()
            for col, name, color in (("train/loss", "Eğitim kaybı", SERIES[0]), ("val/loss", "Validasyon kaybı", SERIES[1]),
                                     ("train/dice", "Eğitim Dice kaybı", SERIES[2])):
                if col in hist:
                    _line(fig, hist["epoch"], hist[col], name, color)
            _show(_layout(fig, "9 · Eğitim ve validasyon kaybı", "Epoch", "Kayıp"))
        else:
            st.info("9–10 · Bu modelin epoch bazlı eğitim geçmişi yok; checkpoint yalnızca son epoch metriklerini "
                    "içeriyor (aşağıda). Yeni eğitimlerde geçmiş `history.csv` ve `best.pth` içine kaydedilir.")
    if histories:
        cols = [("val/pixel_f1", "Val piksel F1", SERIES[0]), ("val/pixel_iou", "Val piksel IoU", SERIES[1]),
                ("val/score", "Val skor", SERIES[2])]
        fig = go.Figure()
        for col, name, color in cols:
            if col in hist:
                _line(fig, hist["epoch"], hist[col], name, color)
        fig.update_yaxes(range=[0, 1])
        _show(_layout(fig, "10 · Epoch bazlı piksel F1 / IoU", "Epoch", "Skor"))

    shown = [m for m in KNOWN_MODELS if dev_mode or m.status == RECOMMENDED]
    metrics = load_checkpoint_metrics(tuple(m.path for m in shown))
    if not metrics.empty:
        keep = [r for r in metrics.index if r == "epoch" or r.startswith("val/")]
        st.markdown("**Checkpoint'lerde kayıtlı son epoch validasyon metrikleri** (eğitim sırasındaki val bölümü; "
                    "sütun adları dosya adı değil, dosyanın gerçek içeriğidir — bkz. `src/model_registry.py`)")
        st.dataframe(metrics.loc[keep].astype(float).round(4), use_container_width=True)
        status = pd.DataFrame([{"Model": m.label, "Kalibrasyon": calibration_label(m.path)}
                               for m in shown if Path(m.path).exists()])
        if not status.empty:
            st.dataframe(status, hide_index=True, use_container_width=True)
        st.caption("`val/image_fpr` ham belge skoruyla (T=1, eşik 0.5) ölçülür; uygulamanın kararı ise kalibre "
                   "sıcaklık + val'de seçilmiş eşik + piksel kuralıyla verilir (Stage E'de val FPR ≈ 0.05).")


def dataset_distribution(meta: dict) -> Optional[tuple[pd.DataFrame, str, str]]:
    """14 numaralı grafik için (tablo, x sütunu, renk sütunu). Yeni çıktılarda benchmark'ın ``splits``
    dosyası, eskide Stage B sentetik metadata'sı; hiçbiri yoksa None."""
    splits_path = meta.get("splits")
    if splits_path and Path(splits_path).is_file():
        frame = pd.read_csv(splits_path, keep_default_na=False)
        frame["Sınıf"] = frame["label"].astype(int).map(LABEL_NAMES)
        frame["subset_name"] = frame["source"].map(SUBSET_NAMES).fillna(frame["source"])
        return frame, "subset_name", "Sınıf"
    if LEGACY_SYN_META.exists():
        frame = pd.read_csv(LEGACY_SYN_META)
        if LEGACY_STAGEB_SPLITS.exists():
            splits = pd.read_csv(LEGACY_STAGEB_SPLITS)
            splits = splits[splits["source"] == "synthetic"]
            split_of = dict(zip(splits["image_path"].str.split("/").str[-1], splits["split"]))
            frame["split"] = frame["image"].str.split("/").str[-1].map(split_of).fillna("—")
        return frame, "doc_type", "lang"
    return None


def section_dataset(df: pd.DataFrame, res: dict, sel: np.ndarray, threshold: float) -> None:
    st.markdown("### D. Veri Seti ve Tahrifat Karakteristikleri")
    subset_colors_map = subset_colors(df["subset_name"])
    ti = int(np.argmin(np.abs(res["thresholds"] - threshold)))
    tp, fp, fn, _ = res["counts"][sel, ti].T
    df = df.assign(pixel_f1=f1_iou(tp, fp, fn)[0])
    forged = df[df["label"] == 1]

    c1, c2 = st.columns(2)
    order = forged.groupby("tamper_type")["pixel_f1"].median().sort_values(ascending=False).index.tolist()
    fig = px.box(forged, x="tamper_type", y="pixel_f1", points="all", category_orders={"tamper_type": order},
                 color_discrete_sequence=[SERIES[0]], hover_data=["subset"])
    fig.update_traces(marker=dict(size=8), line=dict(width=2), showlegend=False)
    fig.update_yaxes(range=[-0.02, 1.02])
    with c1:
        _show(_layout(fig, f"11 · Tahrifat türüne göre piksel F1 (eşik {res['thresholds'][ti]:.2f})", "Tahrifat türü",
                      "Piksel F1"))
    order = {"subset_name": [n for n in SUBSET_NAMES.values() if n in set(df["subset_name"])]}
    fig = px.box(forged, x="subset_name", y=forged["gt_ratio"] * 100, points="all", color="subset_name",
                 color_discrete_map=subset_colors_map, category_orders=order, labels={"y": "Sahte alan (%)"})
    fig.update_traces(marker=dict(size=8), line=dict(width=2))
    with c2:
        _show(_layout(fig, "12 · Sahte alan kaplama oranı (gerçek maske)", "", "Belge alanının %'si"))

    c1, c2 = st.columns(2)
    regions = forged.groupby(["gt_regions", "subset_name"]).size().reset_index(name="Belge sayısı")
    fig = px.bar(regions, x="gt_regions", y="Belge sayısı", color="subset_name", color_discrete_map=subset_colors_map,
                 category_orders=order, barmode="group")
    fig.update_layout(bargap=0.15, bargroupgap=0.05)
    fig.update_xaxes(dtick=1)
    fig.update_traces(marker_line=dict(width=2, color="rgba(0,0,0,0)"))
    with c1:
        _show(_layout(fig, "13 · Belge başına tahrif edilmiş bölge sayısı", "Bağlantılı bölge sayısı", "Belge sayısı"))

    with c2:
        found = dataset_distribution(res["meta"])
        if found is not None:
            meta, xcol, ccol = found
            if "split" in meta and meta["split"].nunique() > 1:
                choice = st.radio("Bölüm", ["Tümü", *sorted(meta["split"].unique())], horizontal=True, key="dist_split")
                meta = meta if choice == "Tümü" else meta[meta["split"] == choice]
            dist = meta.groupby([xcol, ccol]).size().reset_index(name="Görsel sayısı")
            colors = ({"tr": SERIES[0], "en": SERIES[1]} if ccol == "lang" else LABEL_COLORS)
            fig = px.bar(dist, x=xcol, y="Görsel sayısı", color=ccol, color_discrete_map=colors, barmode="relative",
                         labels={"doc_type": "Belge tipi", "lang": "Dil", "subset_name": "Alt küme"})
            fig.update_layout(bargap=0.35)
            # 2px yüzey aralığı: yığılmış segmentler arasında arka plan rengi çizgi
            fig.update_traces(marker_line=dict(width=2, color="rgba(255,255,255,1)"))
            title = ("14 · Değerlendirme bölmesi: alt küme × sınıf" if xcol == "subset_name"
                     else "14 · Stage B sentetik veri: belge tipi × dil (eski)")
            _show(_layout(fig, title, "", "Görsel sayısı"))
        else:
            st.info("14 · Veri seti dağılımı için benchmark'ın splits dosyası bulunamadı.")

    c1, c2 = st.columns(2)
    hover = {"subset_name": True, "width": True, "height": True, "pixel_f1": ":.3f", "infer_s": ":.2f"}
    fig = px.scatter(df, x="megapixels", y="infer_s", color="subset_name", color_discrete_map=subset_colors_map,
                     hover_data=hover, category_orders=order, labels={"megapixels": "Çözünürlük (MP)", "infer_s": "Çıkarım süresi (s)"})
    fig.update_traces(marker=dict(size=9, line=dict(width=2, color="rgba(255,255,255,0.8)")))
    with c1:
        _show(_layout(fig, "15a · Çözünürlük – çıkarım süresi", "Çözünürlük (megapiksel)", "Süre (s)"))
    fig = px.scatter(forged.assign(pixel_f1=forged["pixel_f1"]), x="megapixels", y="pixel_f1", color="subset_name",
                     color_discrete_map=subset_colors_map, hover_data=hover, category_orders=order,
                     labels={"megapixels": "Çözünürlük (MP)", "pixel_f1": "Piksel F1"})
    fig.update_traces(marker=dict(size=9, line=dict(width=2, color="rgba(255,255,255,0.8)")))
    with c2:
        _show(_layout(fig, "15b · Çözünürlük – piksel F1 (sahte belgeler)", "Çözünürlük (megapiksel)", "Piksel F1"))


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

def render_dashboard(cal: Calibration, selected_ckpt: Optional[str], dev_mode: bool = False) -> None:
    """``cal``: seçili modelin (geliştirici modunda ayarlanmış olabilir) kalibrasyonu."""
    threshold, temperature = cal.pixel_threshold, cal.doc_temperature
    st.subheader("🧪 Değerlendirme sonuçları (evaluate.py)")
    eval_dir = pick_result_dir("evaluate", selected_ckpt, "Değerlendirme", dev_mode)
    if eval_dir is not None:
        ev = load_evaluation(str(eval_dir), max(_mtime(p) for p in [eval_dir / "summary.csv",
                                                                     *eval_dir.glob("breakdown_*.csv")]))
        if ev is not None:
            section_evaluation(ev, eval_dir)
    else:
        st.info("evaluate.py sonucu yok. Üretmek için: `python evaluate.py --checkpoint "
                f"{selected_ckpt or DEFAULT_CHECKPOINT} --splits <splits.csv> --out results/<ad>`")
    st.divider()
    st.subheader("📈 Ayrıntılı analiz (benchmark.py)")
    bench_dir = pick_result_dir("benchmark", selected_ckpt, "Benchmark", dev_mode)
    res = load_results(str(bench_dir), _mtime(bench_dir / "meta.json")) if bench_dir else None
    if res is None:
        _no_results(selected_ckpt)
        section_robustness({"robust": None}, set(), temperature, selected_ckpt, dev_mode)
        return

    meta = res["meta"]
    df = res["per_image"].copy()
    df["subset_name"] = df["subset"].map(SUBSET_NAMES).fillna(df["subset"])
    bench_pixel_t = float(meta.get("pixel_temperature", meta.get("temperature", 1.0)))
    st.caption(f"Kaynak: `{bench_dir.as_posix()}` · {meta['created']} · checkpoint `{meta['checkpoint']}` · "
               f"mod `{meta['mode']}` · bölme `{meta.get('splits', 'eski sabit kümeler')}` · piksel olasılıkları "
               f"T={bench_pixel_t:.3f} ile üretildi. Belge sıcaklığı ve eşikler yan paneldeki değerlerden alınır.")
    if abs(bench_pixel_t - cal.pixel_temperature) > 1e-3:
        st.warning(f"Benchmark piksel haritaları T={bench_pixel_t:.3f} ile üretilmiş; seçili piksel T'si "
                   f"{cal.pixel_temperature:.3f}. Piksel eşiğine bağlı grafikler yeniden `benchmark.py` "
                   "çalıştırılana kadar yaklaşık kalır.")
    if res["max_region"] is None:
        st.warning("Bu `benchmark.py` çıktısında bölge alanı (`max_region`) yok; belge kararları eski "
                   "`maks. piksel ≥ eşik` kuralıyla hesaplanıyor ve arayüzdeki karardan farklı olabilir. "
                   "Güncel kural için `python benchmark.py` komutunu yeniden çalıştırın.")

    subsets = st.multiselect("Değerlendirme alt kümeleri", list(df["subset_name"].unique()),
                             default=list(df["subset_name"].unique()))
    keep = df["subset_name"].isin(subsets).to_numpy()
    if not keep.any():
        st.warning("En az bir alt küme seçin.")
        return
    sel = np.flatnonzero(keep)
    df = df.iloc[sel].copy()
    df["doc_score"] = doc_scores(df, temperature)
    ti = int(np.argmin(np.abs(res["thresholds"] - threshold)))
    tp, fp, fn, tn = res["counts"][sel, ti].T
    df["pred_area"] = (tp + fp) / (tp + fp + fn + tn)

    # Özet kartları
    y = df["label"].to_numpy()
    pred = decisions(df["doc_score"], df["max_pixel"], region_at(res, sel, ti), cal.doc_threshold, threshold).to_numpy()
    pf1, piou = f1_iou(tp.sum(), fp.sum(), fn.sum())
    ece, _ = expected_calibration_error(sigmoid(df["doc_logit"].to_numpy() / temperature), y, n_bins=10)
    k = st.columns(5)
    k[0].metric("Görsel (sahte / orijinal)", f"{len(df)} ({int(y.sum())} / {int((1 - y).sum())})")
    k[1].metric("Belge AUC", f"{roc_auc(df['doc_score'].to_numpy(), y):.3f}" if len(np.unique(y)) == 2 else "—")
    k[2].metric("Belge doğruluğu (karar kuralı)", f"%{(pred == y).mean() * 100:.1f}")
    k[3].metric(f"Piksel F1 @ {res['thresholds'][ti]:.2f}", f"{pf1:.3f}", delta=f"IoU {piou:.3f}", delta_color="off")
    k[4].metric(f"ECE (T={temperature:.2f})", f"{ece:.3f}")

    section_performance(df, res, sel, cal)
    section_matrices(df, res, sel, cal)
    section_robustness(res, set(df["image_path"]), temperature, selected_ckpt, dev_mode)
    section_dataset(df, res, sel, threshold)
