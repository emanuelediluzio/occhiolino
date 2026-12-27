"""Prova risoluzioni diverse. Di norma misura sulla validazione; --test usa il test, da lanciare una volta sola."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import CATEGORIES, ROOT, grid_for, load_image, load_mask, load_split
from .evaluate import report
from .features import DEFAULT_MODEL, device, extract_tiled, load_backbone
from .models import MemoryBank, train_head

TILE = int(os.environ.get("QC_TILE", 48))  # lato massimo di un riquadro, in patch


def stream(model, items, grid, tile=TILE):
    patch = model.config.patch_size
    with ThreadPoolExecutor(4) as pool:
        for x in pool.map(lambda it: load_image(it[0], grid, patch), items):
            yield extract_tiled(model, torch.from_numpy(x)[None].to(device()), tile).half()


def fit(model, split, grid, seeds):
    train = split["train"]
    y = np.array([m is not None for _, m in train])
    feats = torch.cat(list(stream(model, train, grid)))
    masks = torch.from_numpy(np.stack([load_mask(m, grid) for _, m in train])).to(device())
    bank = MemoryBank(feats[torch.from_numpy(~y).to(feats.device)])
    return bank, [train_head(feats, masks, grid, seed=s) for s in seeds]


def scores(model, bank, heads, items, grid):
    """Una riga per foto: punteggio della memoria e di ogni testa."""
    out = []
    with torch.inference_mode():
        for f in stream(model, items, grid):
            out.append([float(bank.score(bank.maps(f)))] + [float(h.score(h(f, grid))) for h in heads])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--tokens", type=int, nargs="+", default=[48, 96])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    model = load_backbone(DEFAULT_MODEL)
    for cat in a.categories:
        split = load_split(cat)
        Y = {p: np.array([m is not None for _, m in split[p]]) for p in split}
        for tok in a.tokens:
            t = time.time()
            grid = grid_for(split["train"][0][0], tok)
            bank, heads = fit(model, split, grid, range(a.seeds))
            v = scores(model, bank, heads, split["val"], grid)
            mu, sd = v[~Y["val"]].mean(0), v[~Y["val"]].std(0)
            both = lambda s: ((s - mu) / sd)[:, :1] + ((s - mu) / sd)[:, 1:]
            val = both(v)
            auc = [roc_auc_score(Y["val"], val[:, i]) for i in range(a.seeds)]
            print(f"{cat} {tok}: validazione AUROC memoria {100 * roc_auc_score(Y['val'], v[:, 0]):.1f} "
                  f"insieme {100 * np.mean(auc):.1f}±{100 * np.std(auc):.1f} ({time.time() - t:.0f}s)", flush=True)
            if a.test:
                te = both(scores(model, bank, heads, split["test"], grid))
                rows = [report(val[:, i], Y["val"], te[:, i], Y["test"]) for i in range(a.seeds)]
                print("   TEST " + " ".join(f"{k} {100 * np.mean([r[k] for r in rows]):.1f}±{100 * np.std([r[k] for r in rows]):.1f}" for k in rows[0]), flush=True)
                (ROOT / f"results/{cat}_risoluzione{tok}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
