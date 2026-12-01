"""
Model kaydı: uygulamada, dashboard'da ve dağıtımda gösterilen ağırlık dosyalarının **tek kaynağı**.

Neden gerekli? ``checkpoints/`` altındaki dosya adları içeriklerini yansıtmıyor:
``finetuned_multilingual.pth`` 21.10'da bir Stage C ara modeliyle (epoch 4) ezilmiş, gerçek Stage B
``finetuned_multilingual_stageB.pth`` adıyla kalmıştır; ``stageD/best.pth`` aslında yalnız sentetikle
eğitilmiş bir Stage C çalışmasıdır; ``runs/fast_run`` 3 epoch'luk bir denemedir. Bu modellerin
validasyon yanlış alarm oranı ≈ 1.0'dır (her belgeye "sahte" derler). Etiketler burada içeriğe göre
verilir ve bilinmeyen dosyalar checkpoint içindeki ``config`` / ``metrics`` sözlüğünden otomatik sınıflanır.

Durumlar:
* ``recommended``  — uygulamanın varsayılanı (E1, ``DEFAULT_CHECKPOINT``),
* ``comparison``   — rapor/karşılaştırma için tutulan önceki aşamalar,
* ``experimental`` — ara/deneme modelleri; varsayılan olarak listede gösterilmez.

Arşiv: güvenilmez ara modeller ``tools/archive_artifacts.py`` ile ``_arsiv/`` altına taşınır; kayıttaki yolları
oradadır ve ``list_models(include_archived=True)`` ile isteğe bağlı listelenir. Taşınmadan önce eski yerlerinde
bulunurlarsa ``describe`` aynı etiketi verir.

Kalibrasyon: ``calibration_status`` modelin kendi val kümesinde ``evaluate.py`` ile kalibre edilip
edilmediğini söyler (``predict.Calibration.calibrated``). Kalibrasyon dosyası olmayan ya da yalnızca genel,
elle girilmiş ``checkpoints/calibration.json``'ı (T=1, eşik 0.60) kullanan modeller arayüzde ve karşılaştırma
tablolarında **"kalibre edilmemiş"** olarak işaretlenir.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

RECOMMENDED, COMPARISON, EXPERIMENTAL = "recommended", "comparison", "experimental"
#: Arşivlenmiş ağırlıkların kökü (``tools/archive_artifacts.py``).
ARCHIVE_DIR = "_arsiv"
UNCALIBRATED_LABEL = "kalibre edilmemiş"

#: Validasyonda orijinallerin bu orandan fazlasına "sahte" diyen (ham belge skoru, eşik 0.5) ya da piksel
#: F1'i bu değerin altında kalan modeller "güvenilmez" olarak işaretlenir.
UNRELIABLE_FPR = 0.9
UNRELIABLE_PIXEL_F1 = 0.1


@dataclass(frozen=True)
class ModelInfo:
    path: str
    label: str
    status: str
    note: str = ""


#: Uygulamanın, ``predict.py`` ve ``benchmark.py``'nin varsayılan modeli (val'de seçilen nihai model).
DEFAULT_CHECKPOINT = "checkpoints/E1_b4_imagenet/best.pth"

#: Bilinen ağırlıklar (yol → etiket). Sıra, uygulamadaki listeleme sırasıdır.
KNOWN_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(DEFAULT_CHECKPOINT, "E1 — önerilen (Stage E, ImageNet başlangıcı, gerçek veri v2)", RECOMMENDED,
              "Kalibre (T ve eşik val'de seçildi). Gerçek tabanlı sahte testinde TPR 0.70 / FPR 0.04, AUC 0.857."),
    ModelInfo("checkpoints/V5/best.pth", "V5 — karşılaştırma (E1 + gerçek veri v5, insan yapımı Garanti sahteleri)",
              COMPARISON, "Test kümesi E1'inkinden farklı (veri bölmesi değişti); sayılar doğrudan karşılaştırılamaz. "
                          "Gerçek v5 testinde AUC 0.938 / FPR 0.10; insan testinde AUC 0.674 (E1: 0.744)."),
    ModelInfo("checkpoints/stageE_v2/best.pth", "Stage E v2 — karşılaştırma (DocTamper başlangıcı, gerçek veri v2)",
              COMPARISON, "Kalibre. E1 ile aynı veri, farklı başlangıç ağırlığı."),
    ModelInfo("checkpoints/stageE/best.pth", "Stage E v1 — karşılaştırma (sentetik v4 + gerçek belgeler v1)", COMPARISON,
              "Kalibre (T ve eşik val'de seçildi). Gerçek tabanlı sahte testinde TPR 0.57 / FPR 0.05."),
    # train.py'nin <stage>_best.pth kopyaları best.pth ile aynı dosyadır; listede tekrar görünmesin.
    ModelInfo("checkpoints/E1_b4_imagenet/stageE_best.pth", "E1 kopyası (best.pth ile aynı)", EXPERIMENTAL),
    ModelInfo("checkpoints/V5/stageE_best.pth", "V5 kopyası (best.pth ile aynı)", EXPERIMENTAL),
    ModelInfo("checkpoints/finetuned_multilingual_stageB.pth", "Stage B — karşılaştırma (sentetik + SROIE + DocTamper)",
              COMPARISON, "Val'de orijinallerin %38'ine sahte diyor; dijital belgelerde yanlış alarm verir. "
                          "Kalibre edilmemiş (genel T=1 / eşik 0.60)."),
    ModelInfo("checkpoints/base_doctamper.pth", "Stage A — karşılaştırma (yalnız DocTamper)", COMPARISON,
              "Eğitimde hiç orijinal belge görmedi: belge düzeyinde karar için uygun değil, piksel haritası referansı. "
              "Kalibre edilmemiş."),
    # Arşivlenmiş ara modeller (tools/archive_artifacts.py): yalnız include_archived=True ile listelenir.
    ModelInfo(f"{ARCHIVE_DIR}/checkpoints/finetuned_multilingual.pth",
              "Arşiv — Stage C ara model (epoch 4; eski adı yanıltıcı)", EXPERIMENTAL,
              "Val FPR 1.00, piksel F1 0.07: her belgeye sahte der. Kullanmayın."),
    ModelInfo(f"{ARCHIVE_DIR}/checkpoints/stageD/best.pth", "Arşiv — Stage C/D (yalnız sentetik)", EXPERIMENTAL,
              "Val FPR 0.995: 'alan konumu = sahte' ezberi. Kullanmayın."),
    ModelInfo(f"{ARCHIVE_DIR}/runs/fast_run/best.pth", "Arşiv — 3 epoch deneme (best)", EXPERIMENTAL, "Kullanmayın."),
    ModelInfo(f"{ARCHIVE_DIR}/runs/fast_run/last.pth", "Arşiv — 3 epoch deneme (last)", EXPERIMENTAL, "Kullanmayın."),
)
_BY_PATH = {m.path: m for m in KNOWN_MODELS}


def is_archived(path: str | Path) -> bool:
    return _posix(path).startswith(f"{ARCHIVE_DIR}/")

#: Dağıtımda (HF Spaces) indirilen dosyalar: önerilen model + karşılaştırma modelleri ve kalibrasyonları.
DEPLOY_FILES: tuple[str, ...] = (
    "E1_b4_imagenet/best.pth", "E1_b4_imagenet/calibration.json",
    "stageE/best.pth", "stageE/calibration.json",
    "finetuned_multilingual_stageB.pth", "base_doctamper.pth", "calibration.json",
)


def _posix(path: str | Path) -> str:
    return Path(path).as_posix()


def checkpoint_summary(path: str | Path) -> dict[str, Any]:
    """Checkpoint içindeki aşama, epoch ve son validasyon metrikleri (yükleme maliyeti: tüm dosya)."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config, metrics = ckpt.get("config", {}) or {}, ckpt.get("metrics", {}) or {}
    return {"epoch": ckpt.get("epoch"), "stage": config.get("stage"), "sources": config.get("sources"),
            "streams": config.get("streams", "rgb+srm"), "crop_size": config.get("crop_size"),
            "val_pixel_f1": metrics.get("val/pixel_f1"), "val_image_auc": metrics.get("val/image_auc"),
            "val_image_fpr": metrics.get("val/image_fpr")}


def reliability_warning(summary: dict[str, Any]) -> Optional[str]:
    """Validasyon metriklerine göre model güvenilmezse açıklayıcı uyarı, değilse None."""
    fpr, f1 = summary.get("val_image_fpr"), summary.get("val_pixel_f1")
    reasons = []
    if fpr is not None and fpr == fpr and fpr >= UNRELIABLE_FPR:
        reasons.append(f"validasyonda orijinallerin %{fpr * 100:.0f}'ine sahte demiş")
    if f1 is not None and f1 == f1 and f1 < UNRELIABLE_PIXEL_F1:
        reasons.append(f"validasyon piksel F1 {f1:.3f}")
    if summary.get("sources") == ["doctamper"]:
        reasons.append("yalnız DocTamper ile eğitildi, hiç orijinal belge görmedi")
    return "; ".join(reasons) if reasons else None


def describe(path: str | Path, summary: Optional[dict[str, Any]] = None) -> ModelInfo:
    """Bilinen modelse kayıttaki bilgi; değilse checkpoint içeriğinden türetilmiş etiket.

    Arşive taşınacak bir model henüz eski yerindeyse (``_arsiv/`` öneki olmadan) arşiv kaydının etiketi verilir.
    """
    key = _posix(path)
    if key in _BY_PATH:
        return _BY_PATH[key]
    archived = _BY_PATH.get(f"{ARCHIVE_DIR}/{key}")
    if archived is not None:
        return ModelInfo(key, archived.label.replace("Arşiv —", "Deneysel —"), archived.status, archived.note)
    summary = summary or {}
    stage = summary.get("stage") or "aşama yok"
    status = EXPERIMENTAL if reliability_warning(summary) else COMPARISON
    return ModelInfo(key, f"{key} ({stage}, epoch {summary.get('epoch', '?')})", status)


def list_models(dirs: tuple[str, ...] = ("checkpoints", "runs"), include_experimental: bool = False,
                include_archived: bool = False) -> list[ModelInfo]:
    """Diskteki modeller: önce kayıttakiler (kayıt sırasıyla), sonra diğer .pth dosyaları (en yeni önce).

    ``include_archived``: ``_arsiv/`` altındaki modelleri de listeler (deneysel olarak; ``include_experimental``
    ile birlikte anlamlıdır).
    """
    dirs = dirs + ((ARCHIVE_DIR,) if include_archived else ())
    found = [m for m in KNOWN_MODELS if Path(m.path).is_file() and (include_archived or not is_archived(m.path))]
    known = {m.path for m in found}
    others = sorted((p for d in dirs if Path(d).is_dir() for p in Path(d).rglob("*.pth")
                     if p.stat().st_size > 0 and _posix(p) not in known and not p.name.endswith(".tmp")),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    models = found + [describe(p, _safe_summary(p)) for p in others]
    return [m for m in models if include_experimental or m.status != EXPERIMENTAL]


def calibration_status(path: str | Path):
    """Modelin kalibrasyonu (``predict.Calibration``) — dosya yoksa None. Hiçbir dosya oluşturmaz.

    ``.calibrated`` False ise (dosya yok ya da val'de öğrenilmemiş genel dosya) model "kalibre edilmemiş"tir.
    """
    import json

    from predict import Calibration, find_calibration_file

    calib = find_calibration_file(path)
    if calib is None:
        return None
    try:
        return Calibration.from_dict(json.loads(calib.read_text(encoding="utf-8")), calib)
    except (OSError, ValueError):
        return None


def is_calibrated(path: str | Path) -> bool:
    cal = calibration_status(path)
    return bool(cal is not None and cal.calibrated)


def calibration_label(path: Optional[str | Path]) -> str:
    """Tablolar için kısa durum: "kalibre" ya da "kalibre edilmemiş" (model bilgisi yoksa "—")."""
    if not path:
        return "—"
    return "kalibre" if is_calibrated(path) else UNCALIBRATED_LABEL


def _safe_summary(path: Path) -> dict[str, Any]:
    try:
        return checkpoint_summary(path)
    except Exception:  # Bozuk/eksik dosya: listede yine görünsün, yüklenirken hata verilir.
        return {}
