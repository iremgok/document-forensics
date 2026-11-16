"""
Model karmaşıklığı: parametre sayısı, FLOPs ve 512×512 pencere başına çıkarım süresi.

Mimari karşılaştırmasında doğruluğun yanında maliyeti de raporlamak için. Kodlayıcılar ağırlık
indirilmeden (``encoder_weights=None``) kurulur; sayılar ağırlıklardan bağımsızdır. ``--checkpoint``
verilirse kodlayıcı ve akışlar checkpoint'in ``config``'inden okunur.

Kullanım:
    python tools/model_complexity.py --encoders efficientnet-b4 resnet34 mobilenet_v2 --out results/complexity
    python tools/model_complexity.py --checkpoint "Stage E v2=checkpoints/stageE_v2/best.pth" --streams rgb+srm rgb
Çıktı: ``<out>.csv`` ve ``<out>.md``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import DualStreamForensicNet  # noqa: E402


def to_markdown(table: pd.DataFrame) -> str:
    """``tabulate`` gerektirmeyen basit Markdown tablosu."""
    cols = [str(c) for c in table.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def measure(encoder: str, streams: str, device: str, size: int, runs: int) -> dict:
    model = DualStreamForensicNet(encoder_name=encoder, encoder_weights=None, streams=streams).to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.net.encoder.parameters())
    with torch.no_grad():
        counter = FlopCounterMode(display=False)
        with counter:
            model(x)
        flops = counter.get_total_flops()
        for _ in range(2):  # ısınma
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / runs * 1000
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    return {"kodlayici": encoder, "akislar": streams, "parametre_M": round(params / 1e6, 2),
            "kodlayici_parametre_M": round(encoder_params / 1e6, 2), "GFLOPs_512": round(flops / 1e9, 1),
            f"sure_ms_{device}": round(ms, 1), "boyut_MB_fp32": round(size_mb, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description="Parametre, FLOPs ve çıkarım süresi karşılaştırması")
    p.add_argument("--encoders", nargs="*", default=["efficientnet-b4", "resnet34", "mobilenet_v2"])
    p.add_argument("--streams", nargs="+", default=["rgb+srm"], help="Her kodlayıcı için denenecek akışlar")
    p.add_argument("--checkpoint", action="append", default=[],
                   help="'Ad=yol.pth' — kodlayıcı/akış checkpoint config'inden okunur")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/complexity")
    args = p.parse_args()

    jobs = [(enc, enc, s) for enc in args.encoders for s in args.streams]
    for spec in args.checkpoint:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        config = torch.load(path, map_location="cpu", weights_only=False).get("config", {})
        jobs.append((name, config.get("encoder", "efficientnet-b4"), config.get("streams", "rgb+srm")))

    rows = []
    for name, encoder, streams in jobs:
        row = {"model": name, **measure(encoder, streams, args.device, args.size, args.runs)}
        print(row)
        rows.append(row)
    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(to_markdown(table), encoding="utf-8")
    print(f"-> {out.with_suffix('.csv')}, {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
