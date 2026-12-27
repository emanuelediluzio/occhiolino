"""Esperimento: riaddestra anche gli ultimi strati di DINOv3, partendo dalla testa gia' addestrata.

Misura solo sulla validazione. La memoria dei pezzi buoni resta sulle feature originali.
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import CATEGORIES, grid_for, load_image, load_mask, load_split
from .features import DEFAULT_MODEL, device, extract, load_backbone
from .models import MemoryBank, train_head

features = extract.__wrapped__  # stessa estrazione, ma con i gradienti


def tune(base, head, X, M, y, grid, blocks, steps, seed):
    torch.manual_seed(seed)
    model, head = copy.deepcopy(base), copy.deepcopy(head).train()
    model.requires_grad_(False)
    layers = next(m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == model.config.num_hidden_layers)
    params = [p for b in layers[-blocks:] for p in b.requires_grad_(True).parameters()] if blocks else []
    opt = torch.optim.AdamW([{"params": params, "lr": 2e-5}] * bool(blocks) + [{"params": head.parameters(), "lr": 2e-4}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    good, bad = np.where(~y)[0], np.where(y)[0]
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        idx = np.concatenate([rng.choice(good, 2), rng.choice(bad, 2)])
        x, t = X[idx].to(device()), (M[idx] > 0.1).float().to(device())
        for d in (1, 2):  # specchia foto e maschera insieme
            if rng.random() < 0.5:
                x, t = x.flip(d + 1), t.flip(d)
        logit = head(features(model, x), grid)
        p = logit.sigmoid()
        dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(5.0, device=t.device)) + dice[2:].mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
        opt.step(); sched.step()
    return model.eval(), head.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--blocks", type=int, nargs="+", default=[0, 2], help="0 = solo testa, con le stesse foto specchiate")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    base = load_backbone(DEFAULT_MODEL)
    for cat in a.categories:
        split = load_split(cat)
        grid = grid_for(split["train"][0][0])
        load = lambda part: (torch.from_numpy(np.stack([load_image(p, grid, base.config.patch_size) for p, _ in split[part]])),
                             torch.from_numpy(np.stack([load_mask(m, grid) for _, m in split[part]])),
                             np.array([m is not None for _, m in split[part]]))
        (X, M, y), (Xv, _, yv) = load("train"), load("val")
        ft = lambda m, xs: torch.cat([extract(m, b.to(device())) for b in xs.split(4)])
        f, fv = ft(base, X), ft(base, Xv)
        bank = MemoryBank(f[torch.from_numpy(~y).to(f.device)])
        bs = bank.score(bank.maps(fv)).cpu().numpy()
        z = lambda s: (s - s[~yv].mean()) / s[~yv].std()

        def show(name, s, t=0):
            print(f"{cat} {name}: testa {100 * roc_auc_score(yv, s):.1f} insieme {100 * roc_auc_score(yv, z(s) + z(bs)):.1f} ({t:.0f}s)", flush=True)

        for seed in range(a.seeds):
            head = train_head(f, M.to(device()), grid, seed=seed)
            with torch.inference_mode():
                show(f"seed {seed} di partenza", head.score(head(fv, grid)).cpu().numpy())
            for b in a.blocks:
                t = time.time()
                m2, h2 = tune(base, head, X, M, y, grid, b, a.steps, seed)
                with torch.inference_mode():
                    show(f"seed {seed} strati {b}", h2.score(h2(ft(m2, Xv), grid)).cpu().numpy(), time.time() - t)
                del m2, h2


if __name__ == "__main__":
    main()
