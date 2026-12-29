"""Conferma su prodotti mai usati per nessuna scelta: 8 prodotti di VIADUCT (Fraunhofer, CC BY 4.0).

Confronta la memoria attuale con quella che aggiunge l'ultimo strato di DINOv3, a regole gia' fissate.
"""
import json
import sys
import time

import numpy as np
import torch

from .data import ROOT, grid_for, load_mask
from .evaluate import report
from .features import DEFAULT_MODEL, device, load_backbone
from .generic import head_score, load_base, residuals
from .models import MemoryBank, topk_mean, train_head
from .pieces import zoom_side
from .train import FLIPS, load_features, refine_head

DATA = ROOT / "data/viaduct"


def split(product, n_bad=20, seed=0):
    d = DATA / product
    good = lambda part: [(p, None) for p in sorted((d / part / "good").glob("*.png"))]
    bad = []
    for k in sorted(p for p in (d / "test").iterdir() if p.is_dir() and p.name != "good"):
        ph, ma = sorted(k.glob("*.png")), sorted((d / "ground_truth" / k.name).glob("*.png"))
        assert len(ph) == len(ma) and all(a.stem == b.stem.replace("_mask", "") for a, b in zip(ph, ma)), k
        bad += list(zip(ph, ma))
    bad = [bad[i] for i in np.random.default_rng(seed).permutation(len(bad))]
    # un pugno di difettosi in piu' resta sempre al test
    n_bad = min(n_bad, len(bad) - 10)
    return good("train"), bad[:n_bad], good("val"), good("test") + bad[n_bad:]


def run(model, base, product):
    good, bad, cal, test = split(product)
    side, n = zoom_side([p for p, _ in good])
    grid, ng = grid_for(good[0][0]), len(good)
    train = good + bad
    masks = torch.from_numpy(np.stack([load_mask(m, grid) for _, m in train])).to(device())
    y = np.array([m is not None for _, m in train])
    var = load_features(model, train, grid, FLIPS)
    bank, last = MemoryBank(var[0][:ng]), MemoryBank(var[0][:ng, :, 768:])
    heads = {}
    for k in (5, len(bad)):
        v = [f[:ng + k] for f in var]
        heads[5 if k == 5 else 20] = refine_head(train_head(v[0], masks[:ng + k], grid), v, masks[:ng + k], y[:ng + k], grid)
    del var
    S = {}
    for part, items in (("cal", cal), ("test", test)):
        cols = []
        for i in range(0, len(items), 60):
            f = load_features(model, items[i:i + 60], grid)[0]
            res, nov = residuals(bank, f)
            cols.append(np.stack([bank.score(nov).cpu().numpy(), topk_mean(last.maps(f[..., 768:]), 0.001).cpu().numpy(),
                                  head_score(base, res, grid), head_score(heads[5], f, grid), head_score(heads[20], f, grid)]))
        S[part] = np.concatenate(cols, 1)
    m, s = S["cal"].mean(1, keepdims=True), S["cal"].std(1, keepdims=True)
    Z = {k: (v - m) / s for k, v in S.items()}
    ty = np.array([m is not None for _, m in test])
    rows = []
    for name, use in {"0: attuale (con base)": [0, 2], "0: senza base": [0], "0: + ultimo strato": [0, 1],
                      "0: + ultimo strato e base": [0, 1, 2], "5: attuale": [0, 3], "5: + ultimo strato": [0, 1, 3],
                      "20: attuale": [0, 4], "20: + ultimo strato": [0, 1, 4]}.items():
        a, b = Z["cal"][use].sum(0), Z["test"][use].sum(0)
        r = report(a, np.zeros(len(a), bool), b, ty)
        rows.append({"product": product, "method": name, "zoom": bool(side), "n_cal": len(cal),
                     "n_bad_test": int(ty.sum()), "n_good_test": int((~ty).sum()), **r})
    return rows


if __name__ == "__main__":
    model, base, rows = load_backbone(DEFAULT_MODEL), load_base(), []
    prods = sys.argv[1:] or sorted(p.name for p in DATA.iterdir() if p.is_dir())
    for p in prods:
        t = time.time()
        rows += (r := run(model, base, p))
        torch.mps.empty_cache()
        print(f"\n{p}: test {r[0]['n_bad_test']} difettosi {r[0]['n_good_test']} buoni, soglia su {r[0]['n_cal']}, ingrandimento {r[0]['zoom']}, {time.time() - t:.0f}s")
        for x in r:
            print(f"  {x['method']:27s} AUROC {100 * x['auroc']:5.1f} persi {100 * x['missed']:5.1f} scartati {100 * x['false_reject']:5.1f}", flush=True)
    print("\nMEDIA")
    for m in dict.fromkeys(r["method"] for r in rows):
        v = [r for r in rows if r["method"] == m]
        print(f"  {m:27s} " + " ".join(f"{k} {100 * np.mean([r[k] for r in v]):5.1f}" for k in ("auroc", "missed", "false_reject")))
    if not sys.argv[1:]:
        (ROOT / "results/conferma_viaduct.json").write_text(json.dumps(rows, indent=1))
