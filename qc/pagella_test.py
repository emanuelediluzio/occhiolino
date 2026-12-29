"""Verifica della pagella: la stima fatta con le foto fornite corrisponde al test vero?

Usa i risultati gia' salvati (stesso numero di difettosi: 20, o meno se il prodotto non ne ha abbastanza).
  python -m qc.pagella_test            8 prodotti VIADUCT e 6 prodotti VisA -> results/pagella.json
"""
import json
import sys
import time

import torch

from .confirm import DATA, split
from .data import ROOT
from .pagella import evaluate, photos_of

VISA = ["pcb1", "pcb2", "capsules", "candle", "macaroni2", "fryum"]


def main():
    out, rows = ROOT / "results/pagella.json", []
    for p in sys.argv[1:] or sorted(d.name for d in DATA.iterdir() if d.is_dir()) + VISA:
        t = time.time()
        if (DATA / p).is_dir():
            good, bad, cal, _ = split(p)
            r = evaluate([x for x, _ in good + cal], bad)
        else:
            r = evaluate(*photos_of(p))
        rows.append({"prodotto": p, **r})
        torch.mps.empty_cache()
        print(f"{p:10s} persi {len(r['persi'])}/{r['difettosi']} scartati {len(r['scartati'])}/{r['buoni']} {time.time() - t:.0f}s", flush=True)
        if not sys.argv[1:]:
            out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
