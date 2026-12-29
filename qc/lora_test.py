"""Test del fine-tuning su molti prodotti (qc.lora) contro DINOv3 congelato, con lo stesso protocollo.

  python -m qc.lora_test viaduct    8 prodotti mai usati nel fine-tuning, con base/lora.pt (tutti i VisA)
  python -m qc.lora_test visa       test VisA; ogni prodotto usa il fine-tuning che NON ha visto la sua famiglia
"""
import json
import sys
import time

import numpy as np
import torch

from .confirm import DATA, split as viaduct_split
from .data import ROOT, grid_for, load_mask, load_split
from .evaluate import report
from .features import DEFAULT_MODEL, device, load_backbone
from .generic import ALL, FAMILIES, head_score, zsum
from .lora import FOLDS, LORA, load_lora
from .models import MemoryBank, train_head
from .pieces import GRID, crop_items, photo_scores, zoom_side
from .train import FLIPS, load_features, refine_head

STEPS = 150  # deciso sulla validazione di VisA


def run(model, good, bad, cal, test):
    """AUROC, persi e scartati con 0, 5 e tutti i difettosi. Pezzi piccoli ingranditi come nell'app."""
    side, n = zoom_side([p for p, _ in good])
    prep = (lambda it: crop_items(it, side)) if side else (lambda it: (it, np.arange(len(it))))
    n = n if side else 1
    grid = GRID if side else grid_for(good[0][0])
    (g, _), (c, co), (t, to) = prep(good), prep(cal), prep(test)
    bank = MemoryBank(torch.cat([load_features(model, g[i:i + 100], grid)[0] for i in range(0, len(g), 100)]))
    last = None if side else bank.last_layer()
    heads = []
    for k in (5, len(bad)):
        b = prep(bad[:k])[0]
        # al massimo 100 pezzi sani per la testa: bastano, e la memoria del computer e' limitata
        clean = g + [i for i in b if i[1] is None]
        clean = [clean[i] for i in np.random.default_rng(0).permutation(len(clean))[:100]] if side else clean
        items = clean + [i for i in b if i[1] is not None]
        masks = torch.from_numpy(np.stack([load_mask(i[1], grid, *i[2:]) for i in items])).to(device())
        y = masks.flatten(1).amax(1).cpu().numpy() > 0
        v = load_features(model, items, grid, FLIPS)
        heads.append(refine_head(train_head(v[0], masks, grid), v, masks, y, grid))
        del v
        torch.mps.empty_cache()
    S = {}
    for part, items in (("cal", c), ("test", t)):
        cols = []
        for i in range(0, len(items), 60):
            f = load_features(model, items[i:i + 60], grid)[0]
            cols.append(np.stack([bank.score(bank.maps(f)).cpu().numpy(),
                                  last.score(last.maps(f)).cpu().numpy() if last else np.zeros(len(f)),
                                  *(head_score(h, f, grid) for h in heads)]))
        S[part] = np.concatenate(cols, 1)
    stats = [(x.mean(), max(x.std(), 1e-6)) for x in S["cal"]]
    ty, out = np.array([m is not None for _, m in test]), {}
    for name, use in (("0", [0, 1]), ("5", [0, 1, 2]), ("20", [0, 1, 3])):
        a, b = (photo_scores(zsum(S[p][use], [stats[u] for u in use]), o, len(it), n) for p, o, it in (("cal", co, cal), ("test", to, test)))
        a, b = a[np.isfinite(a)], np.minimum(b, 1e6)
        out[name] = report(a, np.zeros(len(a), bool), b, ty)
    return {"zoom": bool(side), "n_bad_test": int(ty.sum()), "n_good_test": int((~ty).sum()), **out}


def main():
    what, only = sys.argv[1], sys.argv[2:]
    base, tuned, rows = load_backbone(DEFAULT_MODEL), {}, []

    def lora(path):
        if path not in tuned:
            tuned[path] = load_lora(load_backbone(DEFAULT_MODEL), torch.load(path, weights_only=True))
        return tuned[path]

    for p in only or (sorted(d.name for d in DATA.iterdir() if d.is_dir()) if what == "viaduct" else ALL):
        t = time.time()
        if what == "viaduct":
            parts, model = viaduct_split(p), lora(LORA)
        else:
            s = load_split(p)
            parts = ([i for i in s["train"] if not i[1]], [i for i in s["train"] if i[1]], [i for i in s["val"] if not i[1]], s["test"])
            fold = next(k for k, fams in enumerate(FOLDS) if any(p in FAMILIES[f] for f in fams))
            model = lora(ROOT / f"cache/lora_meta{fold}_{STEPS}.pt")
        r = {"product": p, "congelato": run(base, *parts), "lora": run(model, *parts)}
        rows.append(r)
        torch.mps.empty_cache()
        print(f"{p} ({time.time() - t:.0f}s, ingrandimento {r['lora']['zoom']})")
        for k in ("0", "5", "20"):
            print(f"  {k:>2s} difettosi  " + "   ".join(f"{m} " + "/".join(f"{100 * r[m][k][q]:.1f}" for q in ("auroc", "missed", "false_reject")) for m in ("congelato", "lora")), flush=True)
    print("MEDIA (AUROC/persi/scartati)")
    for k in ("0", "5", "20"):
        print(f"  {k:>2s} difettosi  " + "   ".join(f"{m} " + "/".join(f"{100 * np.mean([r[m][k][q] for r in rows]):.1f}" for q in ("auroc", "missed", "false_reject")) for m in ("congelato", "lora")))
    if not only:
        (ROOT / f"results/lora_{what}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
