"""Fine-tuning di DINOv3 su molti prodotti, da usare poi su prodotti mai visti.

Ogni passo imita l'uso vero: qualche foto buona fa da memoria, altre foto (buone e difettose) vanno giudicate.
Si addestrano solo piccole matrici LoRA (Hu et al., 2021) negli ultimi blocchi, in modo che la distanza dalla
patch buona piu' vicina diventi alta sui difetti e bassa sulle variazioni normali.

  python -m qc.lora dev      validazione VisA, su famiglie escluse dal fine-tuning
  python -m qc.lora build    fine-tuning su tutti i 12 prodotti -> base/lora.pt
  python -m qc.lora build --products prodotti/viti prodotti/tappi ...   fine-tuning sui tuoi prodotti

Per usarlo: --model dinov3-small+lora in qc.inspect fit e in qc.pagella. Dopo un nuovo build i modelli gia'
creati con +lora vanno ricreati. Sui prodotti VIADUCT non ha aiutato: confronta le due pagelle, ma su un
prodotto che NON hai messo nel fine-tuning. Su quelli gia' visti la pagella sarebbe troppo ottimista.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import ROOT, grid_for, load_folder, load_image, load_mask, load_split
from .features import DEFAULT_MODEL, device, extract, load_backbone
from .generic import ALL, FAMILIES, head_score, targets
from .models import MemoryBank
from .train import FLIPS, load_features, train_product

features = extract.__wrapped__  # stessa estrazione, ma con i gradienti
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
LORA = ROOT / "base/lora.pt"
# due meta' con famiglie diverse: ciascuna si giudica con il modello rifinito sull'altra
FOLDS = [["schede", "capsule", "snack"], ["anacardi", "candele", "maccheroni", "gomme"]]


class LoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5 * 0.1)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def add_lora(model, blocks=6, rank=8):
    """Aggiunge LoRA a query e value degli ultimi blocchi. Ritorna i parametri da addestrare."""
    model.requires_grad_(False)
    n, params = model.config.num_hidden_layers, []
    layers = next(m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m) == n)
    for block in layers[-blocks:]:
        for name in ("q_proj", "v_proj"):
            lora = LoRA(getattr(block.attention, name), rank).to(device())
            setattr(block.attention, name, lora)
            params += [lora.a, lora.b]
    return params


def lora_state(model):
    return {k: v.cpu() for k, v in model.state_dict().items() if k.endswith((".a", ".b"))}


def load_lora(model, state):
    blocks = len({k.split("attention")[0] for k in state})
    add_lora(model, blocks, next(v for k, v in state.items() if k.endswith(".a")).shape[0])
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys
    return model.eval()


def load_product(cat, patch):
    if Path(cat).is_dir():  # foto proprie: servono i difettosi segnati
        d = load_folder(cat)
        items = [(p, None) for p in d["train_good"] + d["cal_good"]] + d["bad"]
        if len(items) - len(d["bad"]) < 15 or len(d["bad"]) < 5:
            raise SystemExit(f"{cat}: servono almeno 15 foto buone e 5 difettose segnate")
    else:
        split = load_split(cat)
        items = split["train"] + split["val"]
    grid = grid_for(items[0][0])
    # a 8 bit: con molti prodotti insieme la memoria del computer non basta per i valori gia' normalizzati
    X = np.empty((len(items), 3, grid[0] * patch, grid[1] * patch), np.uint8)
    for i, (p, _) in enumerate(items):
        X[i] = np.clip((load_image(p, grid, patch) * STD + MEAN) * 255 + 0.5, 0, 255)
    X = torch.from_numpy(X)
    M = torch.from_numpy(np.stack([load_mask(m, grid) for _, m in items]))
    bad = np.array([m is not None for _, m in items])
    return X, targets(M), np.where(~bad)[0], np.where(bad)[0]


def tune(cats, steps=300, lr=5e-4, refs=4, seed=0, log=50):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_backbone(DEFAULT_MODEL)
    params = add_lora(model)
    calib = nn.Parameter(torch.tensor([20.0, -5.0], device=device()))  # distanza -> probabilita' di difetto
    opt = torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": 0.01},
                             {"params": [calib], "lr": 0.05, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    data = [load_product(c, model.config.patch_size) for c in cats]
    # ogni famiglia pesa uguale: quattro schede non devono contare quattro volte
    fam = [next((f for f, cs in FAMILIES.items() if c in cs), c) for c in cats]
    w = np.array([1 / fam.count(f) for f in fam])
    mean, std = (torch.tensor(v, device=device()) for v in (MEAN, STD))
    t, hist = time.time(), []
    for step in range(steps):
        X, T, good, bad = data[rng.choice(len(data), p=w / w.sum())]
        g = rng.choice(good, refs + 2, replace=False)
        q = np.concatenate([g[refs:], rng.choice(bad, 2, replace=False)])
        ax = FLIPS[rng.integers(4)]
        def get(i):
            x = (X[torch.from_numpy(i)].to(device()).float() / 255 - mean) / std
            return x.flip([d + 1 for d in ax]) if ax else x
        y = T[torch.from_numpy(q)].to(device())
        y = (y.flip(ax) if ax else y).flatten(1)
        with torch.no_grad():
            bank = F.normalize(features(model, get(g[:refs])).flatten(0, 1), dim=-1)
        f = F.normalize(features(model, get(q)), dim=-1)
        dist = torch.stack([1 - (v @ bank.T).max(1).values for v in f])
        logit = calib[0] * dist + calib[1]
        p = logit.sigmoid()
        dice = 1 - (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(5.0, device=y.device)) + dice[2:].mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        hist.append(loss.item())
        if log and (step + 1) % log == 0:
            print(f"  passo {step + 1}: errore {np.mean(hist[-log:]):.3f} ({time.time() - t:.0f}s)", flush=True)
    return model.eval()


def val_auc(model, cat):
    """AUROC di validazione: memoria a tre strati, ultimo strato, somma, somma + testa con 20 difettosi."""
    split = load_split(cat)
    grid = grid_for(split["train"][0][0])
    bank, (head,) = train_product(model, split["train"], grid)
    f = load_features(model, split["val"], grid)[0]
    y = np.array([m is not None for _, m in split["val"]])
    last = bank.last_layer()
    s = [bank.score(bank.maps(f)).cpu().numpy(), last.score(last.maps(f)).cpu().numpy(), head_score(head, f, grid)]
    z = [(v - v[~y].mean()) / v[~y].std() for v in s]
    return [100 * roc_auc_score(y, v) for v in (z[0], z[1], z[0] + z[1], sum(z))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dev", "build"])
    ap.add_argument("--products", nargs="+", default=ALL, help="solo per build: cartelle con buoni/, difettosi/ e maschere/")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--fold", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if a.cmd == "build":
        torch.save(lora_state(tune(a.products, a.steps, a.lr)), LORA)
        return print(f"salvata {LORA}")
    base, out = load_backbone(DEFAULT_MODEL), {}
    for k in a.fold:
        test = [c for f in FOLDS[k] for c in FAMILIES[f]]
        path = ROOT / f"cache/lora_meta{k}_{a.steps}.pt"
        if path.exists():
            model = load_lora(load_backbone(DEFAULT_MODEL), torch.load(path, weights_only=True))
        else:
            model = tune([c for c in ALL if c not in test], a.steps, a.lr)
            path.parent.mkdir(exist_ok=True)
            torch.save(lora_state(model), path)
        for c in test:
            out[c] = {"congelato": val_auc(base, c), "lora": val_auc(model, c)}
            print(c, " ".join(f"{n} " + "/".join(f"{v:.1f}" for v in r) for n, r in out[c].items()), flush=True)
        del model
        torch.mps.empty_cache()
    for n in ("congelato", "lora"):
        print("MEDIA", n, np.mean([r[n] for r in out.values()], 0).round(2))
    (ROOT / f"results/lora_sviluppo_{a.steps}_{a.lr}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
