"""
İki ``forge_real`` çıktısını tek veri setinde birleştirir (ör. v2 + yeni dekontlar → v3).

Yeni belgeler için ``forge_real``'ı **yalnızca yeni klasörde** çalıştırıp sonucu mevcut v2 ile birleştirmek,
v2'deki belgelerin sahte varyantlarını değiştirmez (tüm klasörü yeniden üretmek rastgele sırayı değiştirir).
Kaynak klasörlere dokunulmaz; dosyalar ``--out`` altına kopyalanır.

Kullanım:
    python -m src.forge_real --src data/7_yeni_originals --out data/8_real_forged_yeni --variants 5
    python tools/merge_forged.py --base data/8_real_forged_v2 --add data/8_real_forged_yeni --out data/8_real_forged_v3
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

FILE_COLUMNS = ("image", "mask", "source_pdf")


def main() -> None:
    p = argparse.ArgumentParser(description="forge_real çıktılarını birleştir")
    p.add_argument("--base", required=True)
    p.add_argument("--add", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-existing-groups", action="store_true",
                   help="Eklenen klasör mevcut belgelere yeni görüntü ekleyebilir (ör. human_to_forged.py çıktısı: "
                        "eğitimde olan bir belgenin insan sahtesi aynı grupta kalmalı)")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} boş değil; üzerine yazılmaz. Başka bir --out verin.")
    frames, seen_groups = [], set()
    for folder in [Path(args.base), *map(Path, args.add)]:
        meta = pd.read_csv(folder / "metadata.csv", keep_default_na=False)
        groups = set(meta["group_id"])
        clash = groups & seen_groups
        if clash and not args.allow_existing_groups:
            raise SystemExit(f"{folder}: {len(clash)} belge zaten var (ör. {sorted(clash)[:3]}). "
                             "Aynı belgeyi iki kez eklemeyin.")
        seen_groups |= groups
        copied: set[str] = set()  # aynı PDF bir belgenin tüm varyant satırlarında tekrarlanır
        for col in FILE_COLUMNS:
            if col not in meta:
                continue
            for rel in meta[col]:
                if not rel or rel in copied:
                    continue
                copied.add(rel)
                target = out / rel
                if target.exists():
                    raise SystemExit(f"Dosya adı çakışması: {rel}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(folder / rel, target)
        frames.append(meta)
        print(f"{folder}: {len(meta)} görüntü, {len(groups)} belge")
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(out / "metadata.csv", index=False)
    issuers = merged["group_id"].str.extract(r"^real:([^/]+)/")[0].value_counts().to_dict()
    print(f"-> {out}: {len(merged)} görüntü, {merged['group_id'].nunique()} belge, kurumlar: {issuers}")


if __name__ == "__main__":
    main()
