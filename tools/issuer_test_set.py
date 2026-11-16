"""
Belirli kurumların belgelerinden ``evaluate.py`` için test listesi (splits biçiminde) üretir.

İki kullanım:

1. **Önce** — yeni bankayı hiç görmemiş modelle test (domain shift kanıtı): ``forge_real`` çıktısının
   tüm görüntüleri test olarak işaretlenir::

       python tools/issuer_test_set.py --from-metadata data/8_real_forged_yeni --out results/protocol/yeni_banka_tum.csv

2. **Sonra** — yeni bankayla eğitilmiş model (v3) ile karşılaştırma: v3'ün ``splits.csv``'sinden yalnızca o
   kurumun **test** belgeleri alınır (v3 bunları eğitimde görmedi; v2 bankayı hiç görmedi). İki model aynı
   listede değerlendirilir::

       python tools/issuer_test_set.py --from-splits checkpoints/stageE_v3/splits.csv --issuers akbank \\
           --out results/protocol/yeni_banka_test.csv

Kaggle'da yazılmış splits dosyalarındaki ``/kaggle/.../<veri klasörü>/`` önekleri ``--data-root`` ile değiştirilir.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

COLUMNS = ["image_path", "mask_path", "label", "group_id", "source", "lang", "doc_type", "tamper_type", "split"]


def localize(path: str, data_root: str) -> str:
    """'/kaggle/working/data_v2/8_real_forged_v3/images/x.png' → 'data/8_real_forged_v3/images/x.png'."""
    if not path:
        return path
    path = path.replace("\\", "/")
    match = re.search(r"(?:^|/)(\d_[^/]+/(?:images|masks)/.+)$", path)
    return f"{data_root.rstrip('/')}/{match.group(1)}" if match else path


def main() -> None:
    p = argparse.ArgumentParser(description="Kurum bazlı test listesi")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-metadata", help="forge_real çıktı klasörü (tüm görüntüler test)")
    src.add_argument("--from-splits", help="Eğitimin splits.csv'si")
    p.add_argument("--issuers", nargs="*", default=[], help="Kurum adları (klasör adı). Boş = hepsi")
    p.add_argument("--sets", nargs="+", default=["test"], help="--from-splits ile alınacak bölümler")
    p.add_argument("--data-root", default="data", help="Yerel veri kökü (Kaggle yollarını çevirmek için)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.from_metadata:
        folder = Path(args.from_metadata)
        meta = pd.read_csv(folder / "metadata.csv", keep_default_na=False)
        frame = pd.DataFrame({
            "image_path": [(folder / x).as_posix() for x in meta["image"]],
            "mask_path": [(folder / x).as_posix() if x else "" for x in meta["mask"]],
            "label": meta["label"].astype(int), "group_id": meta["group_id"], "source": "real_forged",
            "lang": meta.get("lang", "tr"), "doc_type": meta.get("doc_type", ""),
            "tamper_type": meta["tamper_type"], "split": "test"})
    else:
        frame = pd.read_csv(args.from_splits, keep_default_na=False)
        frame = frame[frame["split"].isin(args.sets) & (frame["source"] == "real_forged")].copy()
        for col in ("image_path", "mask_path"):
            frame[col] = frame[col].map(lambda x: localize(x, args.data_root))
        frame["split"] = "test"
    if args.issuers:
        issuer = frame["group_id"].str.extract(r"^real:([^/]+)/")[0].str.lower()
        frame = frame[issuer.isin([i.lower() for i in args.issuers])]
    if frame.empty:
        raise SystemExit("Seçilen kurum/bölümde görüntü yok.")
    missing = sum(not Path(x).exists() for x in frame["image_path"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame[COLUMNS].to_csv(out, index=False)
    print(f"-> {out}: {len(frame)} görüntü ({int((frame['label'] == 1).sum())} sahte), "
          f"{frame['group_id'].nunique()} belge; diskte bulunamayan: {missing}")


if __name__ == "__main__":
    main()
