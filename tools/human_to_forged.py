"""
``make_human_masks.py`` çıktısını (insan yapımı sahte + maske) ``forge_real`` biçimine çevirir; böylece
``merge_forged.py`` ile gerçek veri setine eklenip **eğitime** girebilir (grup bazlı train/val/test bölmesiyle).

Sızıntı koruması: orijinal belge eğitim verisinde zaten varsa (aynı PDF metni; ``check_duplicates`` ile aynı
yöntem), insan sahteleri **o belgenin group_id'sini** alır. Böylece bir belgenin orijinali eğitimde, sahtesi
testte olamaz. Orijinalin sahteyle **aynı yöntemle** (aynı dpi, PNG) üretilmiş görüntüsü de label 0 olarak
eklenir; yoksa model "temiz 200 dpi PNG = sahte" kısayolunu öğrenebilir. Bu durumda ``merge_forged.py --allow-existing-groups`` gerekir.

Kullanım:
    python tools/human_to_forged.py --human data/9_human_garanti --raw data/9_human_raw_garanti \\
        --issuer garanti --existing data/7_real_originals data/7_yeni_originals data/7_yeni2_originals \\
        --out data/8_human_garanti
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_duplicates import collect, fingerprint  # noqa: E402

FIELDS = ["image", "mask", "group_id", "label", "tamper_type", "lang", "doc_type", "acquisition",
          "acquisition_source", "channel", "edit_trace", "source_file", "source_pdf", "page", "edits"]


def main() -> None:
    p = argparse.ArgumentParser(description="İnsan sahtelerini forge_real biçimine çevir")
    p.add_argument("--human", required=True, help="make_human_masks.py --out klasörü")
    p.add_argument("--raw", required=True, help="pairs.csv'nin bulunduğu ham klasör (orijinal PDF'ler için)")
    p.add_argument("--issuer", required=True, help="Kurum adı (ör. garanti)")
    p.add_argument("--existing", nargs="*", default=[], help="Eğitimdeki orijinallerin klasörleri")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    human, raw, out = Path(args.human), Path(args.raw), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} boş değil; üzerine yazılmaz.")
    meta = pd.read_csv(human / "metadata.csv", keep_default_na=False)
    pairs = pd.read_csv(raw / "pairs.csv", keep_default_na=False)
    stem_to_original = {Path(o).stem: raw / o for o in pairs["original"]}

    existing = {}
    for path in collect(args.existing):
        rel = path.relative_to(next(Path(e) for e in args.existing if path.is_relative_to(Path(e))))
        existing.setdefault(fingerprint(path), f"real:{rel.with_suffix('').as_posix()}")

    group_map, reused = {}, 0
    for stem, path in stem_to_original.items():
        hit = existing.get(fingerprint(path))
        group_map[stem] = hit or f"real:{args.issuer}/insan_{stem}"
        reused += bool(hit)

    rows = []
    for r in meta.itertuples(index=False):
        group = group_map[r.group_id]
        reuse = not group.endswith(f"/insan_{r.group_id}")
        for col in ("image", "mask"):
            rel = getattr(r, col)
            if rel:
                (out / Path(rel).parent).mkdir(parents=True, exist_ok=True)
                shutil.copy2(human / rel, out / f"{Path(rel).parent}/insan_{Path(rel).name}")
        rows.append({"image": f"images/insan_{Path(r.image).name}",
                     "mask": f"masks/insan_{Path(r.mask).name}" if r.mask else "",
                     "group_id": group, "label": int(r.label), "tamper_type": r.tamper_type, "lang": r.lang,
                     "doc_type": r.doc_type or args.issuer, "acquisition": "digital", "acquisition_source": "insan",
                     "channel": r.channel if r.label == 1 else "banka_orijinal", "edit_trace": "insan",
                     "source_file": "", "source_pdf": "", "page": 0, "edits": "[]"})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FIELDS).to_csv(out / "metadata.csv", index=False)
    n_forged = sum(r["label"] == 1 for r in rows)
    print(f"-> {out}: {len(rows)} görüntü ({n_forged} insan sahtesi, {len(rows) - n_forged} orijinal), "
          f"{len(group_map)} belge; eğitimde zaten olan orijinal: {reused} (onların grubu kullanıldı)")


if __name__ == "__main__":
    main()
