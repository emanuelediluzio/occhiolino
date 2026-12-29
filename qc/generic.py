"""Base generica: una testa addestrata su molti prodotti, che funziona su un prodotto mai visto.

Non guarda le feature DINO grezze (che descrivono l'oggetto) ma la DIFFERENZA tra ogni patch e la
patch buona piu' simile in memoria. Quella differenza significa la stessa cosa su ogni prodotto.

  python -m qc.generic cache                 residui dei prodotti (addestramento e validazione)
  python -m qc.generic test                  test: ogni famiglia di prodotti esclusa dalla sua base
  python -m qc.generic build                 base finale con tutti i prodotti -> base/base.pt
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import ROOT, grid_for, load_mask, load_split
from .evaluate import report
from .features import DEFAULT_MODEL, device, load_backbone
from .models import DefectHead, MemoryBank, train_head
from .train import FLIPS, load_features, refine_head

# prodotti simili stanno nella stessa famiglia: si escludono insieme, altrimenti la prova sarebbe truccata
FAMILIES = {"schede": ["pcb1", "pcb2", "pcb3", "pcb4"], "capsule": ["capsules"], "anacardi": ["cashew"],
            "candele": ["candle"], "maccheroni": ["macaroni1", "macaroni2"], "gomme": ["chewinggum"],
            "snack": ["fryum", "pipe_fryum"]}
ALL = [c for f in FAMILIES.values() for c in f]
CACHE = ROOT / "cache/residui"
BASE = ROOT / "base/base.pt"


@torch.inference_mode()
def residuals(bank, feats):
    """Differenza dalla patch buona piu' vicina, e mappa di novita' (1 - somiglianza)."""
    res, nov = [], []
    for f in feats:
        q = F.normalize(f.float(), dim=-1)
        best = [(c @ bank.bank.T).max(1) for c in q.split(1024)]
        res.append(((q - bank.bank[torch.cat([b.indices for b in best])]) * q.shape[-1] ** 0.5).half())
        nov.append(1 - torch.cat([b.values for b in best]))
    return torch.stack(res), torch.stack(nov)


def targets(masks):
    """Patch difettose; una maschera minuscola tiene almeno la patch piu' coperta."""
    peak = masks.flatten(1).amax(1)[:, None, None]
    return ((masks > 0.1) | ((masks == peak) & (peak > 0))).float()


def fit_head(head, data, steps, lr, seed=0, batch=8):
    """data: lista di (residui, maschere, griglia), una voce per prodotto. Ogni passo usa un prodotto."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(head.train().parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    data = [(x, targets(m), g) for x, m, g in data]
    sides = [(np.where(t.flatten(1).sum(1).cpu() == 0)[0], np.where(t.flatten(1).sum(1).cpu() > 0)[0]) for _, t, _ in data]
    for _ in range(steps):
        k = rng.integers(len(data))
        (x, t, g), (good, bad) = data[k], sides[k]
        idx = torch.from_numpy(np.concatenate([rng.choice(good, batch // 2), rng.choice(bad, batch // 2)])).to(x.device)
        b, y = x[idx].float().to(device()), t[idx].to(device())
        ax = FLIPS[rng.integers(4)]
        if ax:
            b, y = b.unflatten(1, g).flip(ax).flatten(1, 2), y.flip(ax)
        logit = head(b, g)
        p = logit.sigmoid()
        dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(5.0, device=y.device)) + dice[batch // 2:].mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sched.step()
    return head.eval()


@torch.inference_mode()
def head_score(head, x, grid):
    return torch.cat([head.score(head(b.to(device()), grid)) for b in x.split(16)]).cpu().numpy()


LOO = 25  # foto buone di cui si calcola il residuo togliendole dalla memoria


def good_residuals(feats, n=LOO, max_patches=60000):
    """Residui di foto buone rispetto alle ALTRE foto buone (altrimenti sarebbero tutti zero)."""
    out = []
    for i in range(min(n, len(feats))):
        others = torch.cat([feats[:i], feats[i + 1:]])
        out.append(residuals(MemoryBank(others, max_patches), feats[i:i + 1])[0])
    return torch.cat(out)


def cache_product(model, cat):
    """Residui di: 25 buoni e 20 difettosi di addestramento, 50 buoni e 20 difettosi di validazione.

    Salva anche i punteggi di validazione della testa specifica di oggi (qc.train), per confronto.
    """
    split = load_split(cat)
    grid = grid_for(split["train"][0][0])
    n_good = sum(m is None for _, m in split["train"])
    y = np.array([m is not None for _, m in split["train"]])
    m_tr = torch.from_numpy(np.stack([load_mask(m, grid) for _, m in split["train"]])).to(device())
    variants = load_features(model, split["train"], grid, FLIPS)
    val = load_features(model, split["val"], grid)[0]
    bank = MemoryBank(variants[0][:n_good])
    raw = {}
    for n in (5, 20):
        k = n_good + n
        v = [f[:k] for f in variants]
        h = refine_head(train_head(v[0], m_tr[:k], grid), v, m_tr[:k], y[:k], grid)
        raw[str(n)] = torch.from_numpy(head_score(h, val, grid))
    res = torch.cat([good_residuals(variants[0][:n_good]), residuals(bank, variants[0][n_good:])[0]])
    del variants
    res_v, nov = residuals(bank, val)
    masks = torch.cat([m_tr[:LOO].cpu(), m_tr[n_good:].cpu(),
                       torch.from_numpy(np.stack([load_mask(m, grid) for _, m in split["val"]]))])
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save({"res": torch.cat([res, res_v]).cpu(), "nov": bank.score(nov).cpu(), "raw": raw, "grid": grid,
                "masks": masks, "n_train": len(res)}, CACHE / f"{cat}.pt")
    return grid


def load_cache(cat):
    c = torch.load(CACHE / f"{cat}.pt", weights_only=True)
    c["y"] = (c["masks"].flatten(1).amax(1) > 0).numpy()
    return c


def base_head():
    return DefectHead(hidden=64, drop=0.5)  # piccola e con molto dropout: impara meno a memoria


def train_base(cats, seed=0, steps=700):
    torch.manual_seed(seed)
    data = [(c["res"], c["masks"], tuple(c["grid"])) for c in map(load_cache, cats)]
    return fit_head(base_head().to(device()), data, steps, 1e-3, seed)


def load_base():
    head = base_head()
    head.load_state_dict(torch.load(BASE, weights_only=True))
    return head.to(device()).eval()


def zsum(cols, good):
    """Somma dei punteggi, ciascuno riportato alla scala dei pezzi buoni di validazione."""
    return sum((c - m) / d for c, (m, d) in zip(cols, good))


def test_product(model, cat, base):
    split = load_split(cat)
    grid = grid_for(split["train"][0][0])
    train, n_good = split["train"], sum(m is None for _, m in split["train"])
    y = np.array([m is not None for _, m in train])
    masks = torch.from_numpy(np.stack([load_mask(m, grid) for _, m in train])).to(device())
    variants = load_features(model, train, grid, FLIPS)
    bank = MemoryBank(variants[0][:n_good])
    heads = {}
    for n in (5, 20):
        k = n_good + n
        v = [f[:k] for f in variants]
        heads[n] = refine_head(train_head(v[0], masks[:k], grid), v, masks[:k], y[:k], grid)
    del variants
    last = bank.last_layer()
    S, Y = {}, {}
    for part in ("val", "test"):
        Y[part], cols = np.array([m is not None for _, m in split[part]]), []
        for i in range(0, len(split[part]), 70):
            f = load_features(model, split[part][i:i + 70], grid)[0]
            res, nov = residuals(bank, f)
            cols.append(np.stack([bank.score(nov).cpu().numpy(), head_score(base, res, grid),
                                  head_score(heads[5], f, grid), head_score(heads[20], f, grid),
                                  last.score(last.maps(f)).cpu().numpy()]))
        S[part] = np.concatenate(cols, 1)
    stats = [(c.mean(), c.std()) for c in S["val"][:, ~Y["val"]]]
    rows = []
    for name, use in {"0 difettosi, memoria": [0], "0 difettosi, memoria+base": [0, 1],
                      "5 difettosi, senza base": [0, 2], "5 difettosi, con base": [0, 1, 2],
                      "20 difettosi, senza base": [0, 3], "20 difettosi, con base": [0, 1, 3],
                      "0 difettosi, finale": [0, 1, 4], "5 difettosi, finale": [0, 2, 4],
                      "20 difettosi, finale": [0, 3, 4]}.items():
        z = {p: zsum(S[p][use], [stats[u] for u in use]) for p in S}
        rows.append({"category": cat, "method": name, **report(z["val"], Y["val"], z["test"], Y["test"])})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "test", "build"])
    ap.add_argument("--categories", nargs="+", default=ALL)
    a = ap.parse_args()
    if a.cmd == "build":
        BASE.parent.mkdir(exist_ok=True)
        torch.save(train_base(ALL).cpu().state_dict(), BASE)
        return print(f"salvata {BASE}")
    model = load_backbone(DEFAULT_MODEL)
    if a.cmd == "cache":
        for c in a.categories:
            t = time.time()
            print(c, cache_product(model, c), f"{time.time() - t:.0f}s", flush=True)
        return
    rows = []
    for fam, cats in FAMILIES.items():
        if cats := [c for c in cats if c in a.categories]:
            base = train_base([c for c in ALL if c not in FAMILIES[fam]])
            for c in cats:
                t = time.time()
                rows += test_product(model, c, base)
                print(f"{c} {time.time() - t:.0f}s", flush=True)
    for m in dict.fromkeys(r["method"] for r in rows):
        v = [r for r in rows if r["method"] == m]
        print(f"{m:27s}" + " ".join(f"{k} {100 * np.mean([r[k] for r in v]):5.1f}" for k in ("auroc", "missed", "false_reject")))
    if len(rows) == 9 * len(ALL):
        (ROOT / "results/generica_test.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
