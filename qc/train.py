"""Addestramento standard di un prodotto: memoria dei pezzi buoni + testa rifinita con foto specchiate.

  python -m qc.train                 misura sulla validazione
  python -m qc.train --test          misura anche sul test, a impostazioni gia' decise
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import CATEGORIES, ROOT, grid_for, load_image, load_mask, load_split
from .evaluate import report
from .features import DEFAULT_MODEL, device, extract, load_backbone
from .models import MemoryBank, train_head

FLIPS = [(), (1,), (2,), (1, 2)]  # assi (righe, colonne) da specchiare


def load_features(model, items, grid, flips=((),)):
    """Una lista di feature per ogni variante specchiata delle foto."""
    out = [[] for _ in flips]
    with ThreadPoolExecutor(4) as pool:
        images = pool.map(lambda it: load_image(it[0], grid, model.config.patch_size, *it[2:]), items)
        for i in range(0, len(items), 4):
            x = torch.from_numpy(np.stack([next(images) for _ in items[i:i + 4]])).to(device())
            for o, axes in zip(out, flips):
                o.append(extract(model, x.flip([d + 1 for d in axes]) if axes else x).half())
    return [torch.cat(o) for o in out]


def refine_head(head, variants, masks, y, grid, steps=100, seed=0, lr=2e-4):
    """Continua l'addestramento della testa su foto originali e specchiate."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(head.train().parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    good, bad = np.where(~y)[0], np.where(y)[0]
    for _ in range(steps):
        idx = torch.from_numpy(np.concatenate([rng.choice(good, 2), rng.choice(bad, 2)])).to(masks.device)
        v = rng.integers(len(FLIPS))
        t = (masks[idx] > 0.1).float()
        t = t.flip(FLIPS[v]) if FLIPS[v] else t
        logit = head(variants[v][idx], grid)
        p = logit.sigmoid()
        dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(5.0, device=t.device)) + dice[2:].mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sched.step()
    return head.eval()


def train_product(model, train, grid, seeds=(0,)):
    y = np.array([it[1] is not None for it in train])
    masks = torch.from_numpy(np.stack([load_mask(it[1], grid, *it[2:]) for it in train])).to(device())
    variants = load_features(model, train, grid, FLIPS)
    bank = MemoryBank(variants[0][torch.from_numpy(~y).to(device())])
    heads = [refine_head(train_head(variants[0], masks, grid, seed=s), variants, masks, y, grid, seed=s) for s in seeds]
    return bank, heads


@torch.inference_mode()
def score_parts(bank, heads, feats, grid):
    """Una riga per foto: punteggio della memoria, poi di ogni testa."""
    cols = [bank.score(bank.maps(feats))]
    cols += [torch.cat([h.score(h(f, grid)) for f in feats.split(16)]) for h in heads]
    return torch.stack(cols, 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    model = load_backbone(DEFAULT_MODEL)
    for cat in a.categories:
        t, split = time.time(), load_split(cat)
        grid = grid_for(split["train"][0][0])
        bank, heads = train_product(model, split["train"], grid, range(a.seeds))
        Y = {p: np.array([m is not None for _, m in split[p]]) for p in split}
        parts = {p: score_parts(bank, heads, load_features(model, split[p], grid)[0], grid)
                 for p in (("val", "test") if a.test else ("val",))}
        g = parts["val"][~Y["val"]]
        S = {p: (lambda z: z[:, :1] + z[:, 1:])((s - g.mean(0)) / g.std(0)) for p, s in parts.items()}
        auc = [100 * roc_auc_score(Y["val"], S["val"][:, i]) for i in range(a.seeds)]
        print(f"{cat}: validazione AUROC {np.mean(auc):.1f}±{np.std(auc):.1f} ({time.time() - t:.0f}s)", flush=True)
        if a.test:
            rows = [report(S["val"][:, i], Y["val"], S["test"][:, i], Y["test"]) for i in range(a.seeds)]
            print("   test " + " ".join(f"{k} {100 * np.mean([r[k] for r in rows]):.1f}±{100 * np.std([r[k] for r in rows]):.1f}" for k in rows[0]), flush=True)
            (ROOT / f"results/{cat}_finale.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
