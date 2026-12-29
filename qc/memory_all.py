"""Esperimento: quali strati usare nella memoria e come sommarli, su tutti i prodotti (mai sul test).

  python -m qc.memory_all            calcola i punteggi grezzi -> cache/punteggi/<prodotto>.npz
  python -m qc.memory_all table      confronta le combinazioni

La scala di ogni punteggio viene dalle 50 foto buone di validazione, l'AUROC dalle altre 100 buone e 40 difettose.
"""
import json
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import ROOT, grid_for
from .features import DEFAULT_MODEL, load_backbone
from .generic import ALL
from .memory_test import bank_of, dev_split, novelty
from .pieces import GRID, crop_items, photo_scores, zoom_side
from .train import load_features

OUT = ROOT / "cache/punteggi"
LAYER = {"tre": slice(None), "6": slice(0, 384), "9": slice(384, 768), "12": slice(768, None)}
TOPS = {"0.1": 0.001, "0.3": 0.003, "1": 0.01}
N_CAL = 50
COMBOS = {"attuale: tre/1": ["tre/1"], "12/0.1": ["12/0.1"], "tre/1 + 12/1": ["tre/1", "12/1"], "tre/1 + 12/0.3": ["tre/1", "12/0.3"],
          "tre/1 + 12/0.1": ["tre/1", "12/0.1"], "tre/0.3 + 12/0.3": ["tre/0.3", "12/0.3"],
          "tre/0.3 + 12/0.1": ["tre/0.3", "12/0.1"], "6/1 + 9/1 + 12/1": ["6/1", "9/1", "12/1"],
          "6/0.3 + 9/0.3 + 12/0.3": ["6/0.3", "9/0.3", "12/0.3"], "9/1 + 12/1": ["9/1", "12/1"],
          "somma mappe/1": ["mappe/1"], "somma mappe/0.3": ["mappe/0.3"], "somma mappe/0.1": ["mappe/0.1"]}


def run(model, cat):
    good, dev = dev_split(cat)
    y = np.array([b for _, b in dev])
    train, items = [(p, None) for p in good], [(p, None) for p, _ in dev]
    side, n = zoom_side(good)
    if side:
        grid, (train, _), (items, own) = GRID, crop_items(train, side), crop_items(items, side)
    else:
        grid, own, n = grid_for(good[0]), np.arange(len(items)), 1
    f = load_features(model, train, grid)[0]
    banks = {l: bank_of(f[..., sl], 60000) for l, sl in LAYER.items()}
    del f
    S, scale = {}, None
    for i in range(0, len(items), 60):
        f = load_features(model, items[i:i + 60], grid)[0]
        maps = {l: novelty(b, f[..., LAYER[l]]) for l, b in banks.items()}
        scale = scale or {l: m[:40].mean() for l, m in maps.items()}  # prime foto: buone di validazione
        maps["mappe"] = sum(maps[l] / scale[l] for l in ("6", "9", "12"))
        for l, m in maps.items():
            for q, frac in TOPS.items():
                S.setdefault(f"{l}/{q}", []).append(m.topk(max(1, round(m.shape[1] * frac)), 1).values.mean(1).cpu().numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{cat}.npz", y=y, own=own, n=n, zoom=bool(side), keys=list(S), S=np.stack([np.concatenate(v) for v in S.values()]))


def table():
    res = {}
    for cat in ALL:
        d = np.load(OUT / f"{cat}.npz")
        y, own, s = d["y"], d["own"], dict(zip(d["keys"], d["S"]))
        cal = own < N_CAL
        assert not y[:N_CAL].any()
        for name, use in COMBOS.items():
            z = sum((s[k] - s[k][cal].mean()) / s[k][cal].std() for k in use)
            p = photo_scores(z, own, len(y), int(d["n"]))
            p = np.where(np.isinf(p), 1e6, p)
            res.setdefault(name, {})[cat] = 100 * roc_auc_score(y[N_CAL:], p[N_CAL:])
    print(" " * 24 + " ".join(f"{c[-8:]:>8s}" for c in ALL) + "   media minimo")
    for k, r in res.items():
        v = list(r.values())
        print(f"{k:24s}" + " ".join(f"{x:8.1f}" for x in v) + f"  {np.mean(v):6.2f} {min(v):6.1f}")
    (ROOT / "results/memoria_sviluppo.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    else:
        model = load_backbone(DEFAULT_MODEL)
        for c in sys.argv[1:] or ALL:
            t = time.time()
            run(model, c)
            torch.mps.empty_cache()
            print(f"{c} {time.time() - t:.0f}s", flush=True)
