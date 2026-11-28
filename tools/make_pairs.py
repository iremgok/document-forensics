"""
İnsan yapımı sahteleri orijinalleriyle **metin ya da görüntü benzerliğine göre** eşleştirip ``make_human_masks.py`` için
``pairs.csv`` yazar. Dosya adlarının eşleşmesi gerekmez.

Sahte ve orijinal ikisi de metin katmanlı PDF ise **metin** karşılaştırılır (beyaz katman alttaki metni
silmez; aynı bankanın şablonları görüntüce çok benzediği için metin çok daha ayırt edicidir): fark =
1 − (ortak sözcük oranı, Jaccard) × 100. Aksi halde ilk sayfalar küçük boyutta rasterleştirilip ortalama mutlak
piksel farkı (0–255) kullanılır. ``fark`` en yakın, ``ikinci_fark`` en yakın ikinci aday: ikisi birbirine çok
yakınsa eşleşme belirsizdir, elle kontrol edin.

Sahte adı ``<orijinal adı>_...`` biçimindeyse (ör. ``garanti_07.pdf`` → ``garanti_07_beyaz_tutar.pdf``) eş
doğrudan **addan** alınır; benzerlik yalnızca adla eşleşmeyen dosyalar için kullanılır (aynı şablondaki
dekontların metni birbirine çok yakın olabilir). Kanal da addan alınır: ``beyaz`` → ``beyaz_katman``,
``metin`` → ``metin_duzenleme`` (yoksa ``--channel``).

Sahtecilik türü dosya adındaki anahtar sözcükten alınır (tutar, iban, isim/ad, tarih, aciklama); yoksa ``insan``.

Kullanım:
    python tools/make_pairs.py --raw data/9_human_raw_garanti --doc-type garanti --channel beyaz_katman
    → data/9_human_raw_garanti/pairs.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.make_human_masks import load  # noqa: E402

EXTS = {".pdf", ".png", ".jpg", ".jpeg"}
TYPES = {"tutar": "tutar", "iban": "iban", "isim": "isim", "ad_": "isim", "tarih": "tarih", "aciklama": "aciklama"}
SIZE = (300, 420)  # genişlik, yükseklik: karşılaştırma için küçük gri görüntü


def thumb(path: Path) -> np.ndarray:
    gray = cv2.cvtColor(load(path, 60), cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def words(path: Path) -> set[str]:
    if path.suffix.lower() != ".pdf":
        return set()
    import fitz

    with fitz.open(path) as doc:
        return set(" ".join(page.get_text() for page in doc).lower().split())


def distance(f_words, f_thumb, o_words, o_thumb) -> float:
    if f_words and o_words:
        return 100.0 * (1.0 - len(f_words & o_words) / len(f_words | o_words))
    return float(np.abs(f_thumb - o_thumb).mean())


def channel(name: str, default: str) -> str:
    low = name.lower()
    return "beyaz_katman" if "beyaz" in low else "metin_duzenleme" if "metin" in low else default


def tamper_type(name: str) -> str:
    low = name.lower()
    return next((t for key, t in TYPES.items() if key in low), "insan")


def main() -> None:
    p = argparse.ArgumentParser(description="Sahte–orijinal eşleştirme (görsel benzerlik)")
    p.add_argument("--raw", required=True, help="İçinde orijinaller/ ve sahteler/ olan klasör")
    p.add_argument("--doc-type", default="")
    p.add_argument("--channel", default="beyaz_katman")
    p.add_argument("--volunteer", default="")
    p.add_argument("--out", default=None, help="Varsayılan: <raw>/pairs.csv")
    args = p.parse_args()

    raw = Path(args.raw)
    originals = sorted(f for f in (raw / "orijinaller").rglob("*") if f.suffix.lower() in EXTS)
    forgeries = sorted(f for f in (raw / "sahteler").rglob("*") if f.suffix.lower() in EXTS)
    if not originals or not forgeries:
        raise SystemExit(f"{raw}/orijinaller ve {raw}/sahteler klasörlerinde dosya olmalı.")
    print(f"{len(originals)} orijinal, {len(forgeries)} sahte karşılaştırılıyor...")
    orig_feats = [(words(f), thumb(f)) for f in originals]
    rows = []
    for forged in forgeries:
        fw, ft = words(forged), thumb(forged)
        diffs = np.array([distance(fw, ft, ow, ot) for ow, ot in orig_feats])
        order = np.argsort(diffs)
        # Önce ad: sahte adı "<orijinal adı>_" ile başlıyorsa o orijinal (en uzun eşleşen ad).
        by_name = [k for k, o in enumerate(originals) if forged.stem.lower().startswith(o.stem.lower() + "_")]
        if by_name:
            k = max(by_name, key=lambda j: len(originals[j].stem))
            method = "ad"
            order = np.array([k] + [j for j in order if j != k])
        else:
            method = "metin" if fw and orig_feats[order[0]][0] else "goruntu"
        best = originals[order[0]]
        second = float(diffs[order[1]]) if len(order) > 1 else float("nan")
        rows.append({"original": best.relative_to(raw).as_posix(), "forged": forged.relative_to(raw).as_posix(),
                     "volunteer": args.volunteer, "tamper_type": tamper_type(forged.stem),
                     "doc_type": args.doc_type, "channel": channel(forged.stem, args.channel),
                     "yontem": method,
                     "fark": round(float(diffs[order[0]]), 2), "ikinci_fark": round(second, 2)})
    table = pd.DataFrame(rows)
    out = Path(args.out) if args.out else raw / "pairs.csv"
    table.to_csv(out, index=False)
    unsure = table[(table["yontem"] != "ad") & ((table["ikinci_fark"] - table["fark"]) < 5.0)]
    if (table["yontem"] == "ad").any():
        print(f"{int((table['yontem'] == 'ad').sum())} çift dosya adıyla eşleşti.")
    print(table[["original", "forged", "tamper_type", "yontem", "fark", "ikinci_fark"]].to_string(index=False))
    print(f"-> {out}: {len(table)} çift; eşi kullanılmayan orijinal: "
          f"{len(set(o.relative_to(raw).as_posix() for o in originals) - set(table['original']))}")
    if len(unsure):
        print(f"UYARI: {len(unsure)} eşleşme belirsiz (en yakın iki aday arasındaki fark < 5). pairs.csv'de kontrol edin.")


if __name__ == "__main__":
    main()
