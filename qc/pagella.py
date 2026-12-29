"""Pagella: quanti difettosi perde e quanti buoni scarta il modello di un prodotto, stimato con le sue stesse foto.

  python -m qc.pagella mio_prodotto/

A turno una parte delle foto resta fuori, il modello si crea con le altre e giudica quelle escluse.
Nessuna foto viene giudicata da un modello che l'ha gia' vista. La stima dei difettosi persi segue bene il
test vero (vedi README). Quella dei buoni scartati no: la soglia e' scelta per scartarne circa il 5%, quindi
viene sempre vicina a quel valore, mentre su foto di altri giorni possono essere molti di piu'.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta

from .data import grid_for, list_photos, load_folder, load_mask, load_split
from .features import DEFAULT_MODEL, device, load_backbone
from .generic import load_base, zsum
from .inspect import MIN_BAD, calibrate, scores
from .models import MemoryBank, train_head
from .pieces import GRID, crop_items, photo_scores, zoom_side
from .train import FLIPS, load_features, refine_head

MAX_PHOTOS, MAX_PIECES = 150, 600  # foto buone usate al massimo, per non esaurire la memoria
FLIPPED = 75  # foto o pezzi buoni usati per addestrare la testa


def photos_of(product):
    """(buone, difettose) dove le difettose sono (foto, maschera o None se il difetto non e' segnato)."""
    if Path(product).is_dir():
        d = load_folder(product)
        marked = dict(d["bad"])
        return d["train_good"] + d["cal_good"], [(p, marked.get(p)) for p in list_photos(Path(product) / "difettosi")]
    split = load_split(product)
    return [p for k in ("train", "val") for p, m in split[k] if m is None], [it for it in split["train"] if it[1]]


def interval(k, n, level=0.9):
    """Intervallo di Clopper-Pearson per k casi su n."""
    a = (1 - level) / 2
    return [0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def evaluate(good, bad, name=DEFAULT_MODEL, seed=0):
    rng = np.random.default_rng(seed)
    model = load_backbone(name)
    side, n_pieces = zoom_side(good)
    n_pieces = n_pieces if side else 1
    good = [good[i] for i in rng.permutation(len(good))[:min(MAX_PHOTOS, MAX_PIECES // n_pieces)]]
    bad = [bad[i] for i in rng.permutation(len(bad))]
    ng, nb = len(good), len(bad)
    use_head = sum(m is not None for _, m in bad) >= MIN_BAD
    photos = [(p, None) for p in good] + bad
    if side:
        grid, (items, owner) = GRID, crop_items(photos, side)
    else:
        grid, items, owner = grid_for(good[0]), photos, np.arange(len(photos))
    third = np.arange(ng) % 3
    runs = min(6, nb) if use_head else 3
    turn = np.arange(nb) % runs  # turno in cui ogni difettosa resta fuori
    is_good = owner < ng
    kind = np.where(is_good, third[np.minimum(owner, ng - 1)], -1)
    held = np.where(is_good, -1, turn[np.maximum(owner - ng, 0)] if nb else -1)
    feats = load_features(model, items, grid)[0]

    # memoria: una per ogni terzo di buone escluso
    mem, base = {}, None if use_head or side or name.endswith("+lora") else load_base()
    for t in range(3):
        bank = MemoryBank(feats[torch.from_numpy(np.flatnonzero(is_good & (kind != t))).to(feats.device)])
        last = None if side else bank.last_layer()
        for i in np.flatnonzero((kind == t) | (~is_good & (held % 3 == t))):
            mem[i] = scores(bank, last, base, base is not None, feats[i:i + 1], grid)[0]

    if use_head:
        marked = np.array([m is not None for _, m in photos])[owner]
        masks = np.stack([load_mask(it[1], grid, *it[2:]) for it in items])
        # i pezzi sani delle foto difettose segnate valgono come buoni, quelle non segnate non si usano
        pool = np.sort(np.concatenate([rng.permutation(np.flatnonzero(is_good))[:FLIPPED], np.flatnonzero(marked)]))
        flipped = [feats[torch.from_numpy(pool).to(feats.device)]] + load_features(model, [items[i] for i in pool], grid, FLIPS[1:])
        masks = torch.from_numpy(masks[pool]).to(device())
        y = masks.flatten(1).amax(1).cpu().numpy() > 0

    wrong_good, wrong_bad = [], []
    for r in range(runs):
        t = r % 3
        cal, test = np.flatnonzero(kind == t), np.flatnonzero(~is_good & (held == r))
        s = {i: mem[i] for i in (*cal, *test)}
        if use_head:
            k = np.flatnonzero((kind[pool] != t) & (held[pool] != r))
            ix = torch.from_numpy(k).to(device())
            v = [f[ix] for f in flipped]
            head = refine_head(train_head(v[0], masks[ix], grid), v, masks[ix], y[k], grid)
            with torch.inference_mode():
                s = {i: x + [float(head.score(head(feats[i:i + 1], grid)))] for i, x in s.items()}
            del v
        arr = lambda ids: np.array([s[i] for i in ids])
        judge = lambda ids, who, st: photo_scores(zsum(arr(ids).T, st), owner[ids], who + 1, n_pieces)[who] if len(ids) else np.inf
        renum = lambda ids: np.unique(owner[ids], return_inverse=True)[1]
        stats, thr = calibrate(arr(cal), renum(cal), len(np.unique(owner[cal])), n_pieces)
        wrong_bad += [q for q in np.flatnonzero(turn == r) if judge(test[owner[test] == ng + q], ng + q, stats) <= thr]
        if r < 3:  # ogni buona contro la soglia decisa dalle altre
            for q in np.flatnonzero(third == t):
                rest = cal[owner[cal] != q]
                st, th = calibrate(arr(rest), renum(rest), len(np.unique(owner[rest])), n_pieces)
                if judge(cal[owner[cal] == q], q, st) > th:
                    wrong_good.append(q)
    return {"buoni": ng, "scartati": [Path(good[q]).name for q in sorted(wrong_good)], 
            "difettosi": nb, "persi": [Path(bad[q][0]).name for q in sorted(wrong_bad)],
            "persi_tra": interval(len(wrong_bad), nb) if nb else None}


def judge_report(r):
    """Giudizio in parole e consigli, a partire dal risultato di evaluate."""
    nb, ng, lost, rejected = r["difettosi"], r["buoni"], len(r["persi"]), len(r["scartati"])
    if not nb:
        title = "Non so quanti difettosi perde"
    elif lost > 0.2 * nb:
        title = "Non ancora affidabile"
    elif r["persi_tra"][1] <= 0.15 and rejected <= 0.1 * ng:
        title = "Buon punto di partenza"
    else:
        title = "Promettente, ma da confermare"
    tips = []
    if not nb:
        tips.append("Aggiungi foto di pezzi difettosi, meglio 20: senza, posso stimare solo i buoni scartati.")
    elif nb < 20:
        tips.append(f"Aggiungi foto di difettosi: ne hai {nb}. Con almeno 20 la stima è più precisa e di solito il modello ne perde meno.")
    if lost:
        tips.append("Aggiungi altre foto con difetti simili a quelli persi. Se il difetto è piccolo, fotografa più da vicino.")
    if ng < 75:
        tips.append(f"Aggiungi foto di pezzi buoni: ne hai {ng}, meglio 75 o più, con giorni e luci diversi.")
    if rejected > 0.1 * ng:
        tips.append("Scarta troppi pezzi buoni: aggiungi altre foto simili a quelle scartate.")
    if nb >= 20 and lost > 0.2 * nb:
        tips.append("Se con più foto non migliora, probabilmente Occhiolino non è adatto a questo prodotto.")
    if not tips:
        tips.append("Prima di fidarti, prova foto nuove scattate in un altro giorno nella scheda Controlla.")
    return {"giudizio": title, "consigli": tips}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("product")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="dinov3-small+lora per la versione rifinita")
    a = ap.parse_args()
    t, r = time.time(), evaluate(*photos_of(a.product), a.model)
    pct = lambda v: f"tra {100 * v[0]:.0f}% e {100 * v[1]:.0f}%"
    v = judge_report(r)
    print(v["giudizio"])
    if r["difettosi"]:
        print(f"Difettosi persi: {len(r['persi'])} su {r['difettosi']} (valore vero probabile {pct(r['persi_tra'])}) {' '.join(r['persi'])}")
    else:
        print("Difettosi persi: non si può stimare senza foto difettose")
    print(f"Buoni scartati: {len(r['scartati'])} su {r['buoni']} (la soglia punta al 5%; su foto di altri giorni possono essere di più) {' '.join(r['scartati'])}")
    print("\n".join("- " + c for c in v["consigli"]))
    print(f"{time.time() - t:.0f} secondi")


if __name__ == "__main__":
    main()
