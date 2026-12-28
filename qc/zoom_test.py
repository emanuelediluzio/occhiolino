"""Test dell'ingrandimento dei pezzi sui prodotti dove si attiva da solo.

  python -m qc.zoom_test macaroni1 macaroni2 candle
"""
import argparse
import json
import time

import numpy as np
import torch

from .data import ROOT, load_split
from .evaluate import report
from .features import DEFAULT_MODEL, load_backbone
from .pieces import GRID, crop_items, photo_scores, zoom_side
from .train import load_features, score_parts, train_product


def run(model, cat):
    split = load_split(cat)
    n_good = sum(m is None for _, m in split["train"])
    side, n = zoom_side([p for p, _ in split["train"][:n_good]])
    if side is None:
        raise SystemExit(f"{cat}: l'ingrandimento non si attiva (pezzi piu' frequenti: {n})")
    Y = {p: np.array([m is not None for _, m in split[p]]) for p in ("val", "test")}
    P = {5: {}, 20: {}}
    models = {k: train_product(model, crop_items(split["train"][:n_good + k], side)[0], GRID) for k in P}
    own = {}
    for part in Y:
        items, own[part] = crop_items(split[part], side)
        got = {k: [] for k in P}
        for i in range(0, len(items), 200):
            f = load_features(model, items[i:i + 200], GRID)[0]
            for k, (bank, heads) in models.items():
                got[k].append(score_parts(bank, heads, f, GRID))
        for k in P:
            P[k][part] = np.concatenate(got[k])
    rows, g = [], ~Y["val"][own["val"]]
    for name, k, cols in (("0 difettosi", 5, [0]), ("5 difettosi", 5, [0, 1]), ("20 difettosi", 20, [0, 1])):
        m, d = P[k]["val"][g].mean(0), P[k]["val"][g].std(0)
        S = {p: photo_scores(((P[k][p] - m) / d)[:, cols].sum(1), own[p], len(Y[p]), n) for p in Y}
        S = {p: np.where(np.isinf(s), 1e6, s) for p, s in S.items()}
        rows.append({"category": cat, "method": name, "wrong_count": int((S["test"] == 1e6).sum()),
                     **report(S["val"], Y["val"], S["test"], Y["test"])})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("categories", nargs="+")
    model = load_backbone(DEFAULT_MODEL)
    for cat in ap.parse_args().categories:
        t, rows = time.time(), run(model, cat)
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None
        (ROOT / f"results/{cat}_ingrandita.json").write_text(json.dumps(rows, indent=1))
        for r in rows:
            print(f"{cat} {r['method']:12s} AUROC {100 * r['auroc']:.1f} persi {100 * r['missed']:.1f} scartati {100 * r['false_reject']:.1f} conteggio errato {r['wrong_count']}", flush=True)
        print(f"  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
