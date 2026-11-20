"""
Yeni belgelerin mevcut veride (eğitim orijinalleri, insan testi) zaten olup olmadığını kontrol eder.

Aynı dekont farklı bir dosya adıyla ya da yeniden indirilerek gelebilir; dosya baytları değişse de
PDF'in metin katmanı aynı kalır. Bu yüzden karşılaştırma **normalize edilmiş metin** üzerinden yapılır
(boşluklar silinir, küçük harfe çevrilir). Metin katmanı olmayan dosyalar (PNG/JPG) bayt özetiyle karşılaştırılır.

Kullanım:
    python tools/check_duplicates.py --new data/7_yeni_originals \\
        --against data/7_real_originals data/9_human_raw

Eşleşme varsa o dosyayı yeni klasörden çıkarın: aynı belge hem eğitimde hem testte olursa veri sızıntısı olur.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # eski PyMuPDF sürümleri
    import fitz

EXTS = {".pdf", ".png", ".jpg", ".jpeg"}


def fingerprint(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with fitz.open(path) as doc:
            text = "".join(page.get_text() for page in doc)
        text = re.sub(r"\s+", "", text).lower()
        if text:
            return "metin:" + hashlib.sha1(text.encode("utf-8")).hexdigest()
    return "bayt:" + hashlib.sha1(path.read_bytes()).hexdigest()


def collect(folders: list[str]) -> list[Path]:
    return sorted(p for f in folders for p in Path(f).rglob("*") if p.suffix.lower() in EXTS)


def main() -> None:
    p = argparse.ArgumentParser(description="Yeni belgelerde tekrar / sızıntı kontrolü")
    p.add_argument("--new", required=True, help="Yeni belgelerin klasörü")
    p.add_argument("--against", nargs="+", required=True, help="Karşılaştırılacak mevcut klasörler")
    args = p.parse_args()

    existing: dict[str, Path] = {}
    for path in collect(args.against):
        existing.setdefault(fingerprint(path), path)
    new_files = collect([args.new])
    seen: dict[str, Path] = {}
    problems = 0
    for path in new_files:
        fp = fingerprint(path)
        if fp in existing:
            print(f"ZATEN VAR : {path}  ==  {existing[fp]}")
            problems += 1
        elif fp in seen:
            print(f"YENIDE IKI KEZ: {path}  ==  {seen[fp]}")
            problems += 1
        else:
            seen[fp] = path
    print(f"{len(new_files)} yeni dosya, {len(existing)} mevcut dosya; sorunlu: {problems}")
    if problems:
        raise SystemExit("Yukarıdaki dosyaları yeni klasörden çıkarın, sonra tekrar çalıştırın.")


if __name__ == "__main__":
    main()
