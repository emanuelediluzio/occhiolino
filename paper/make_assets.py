"""Builds every table and figure of the paper from results/*.json, so no number is typed by hand."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/generated"
load = lambda n: json.loads((ROOT / f"results/{n}.json").read_text())
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C = {"0": "#b8c4d0", "5": "#6d9bd1", "20": "#173f73"}
NAMES = {"pcb1": "pcb1", "pcb2": "pcb2", "pcb3": "pcb3", "pcb4": "pcb4", "capsules": "capsules", "cashew": "cashew",
         "candle": "candle", "macaroni1": "macaroni1", "macaroni2": "macaroni2", "chewinggum": "chewinggum",
         "fryum": "fryum", "pipe_fryum": "pipe\\_fryum"}
ZOOM = ("macaroni1", "macaroni2", "candle")
KEYS = ("auroc", "missed", "false_reject")


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


# --- VisA, deployed system: whole photo, except zoomed products
whole = {(r["category"], r["method"]): [100 * r[k] for k in KEYS] for r in load("generica_test")}
visa = {}
for c in NAMES:
    z = {r["method"].split()[0]: [100 * r[k] for k in KEYS] for r in load(f"{c}_ingrandita")} if c in ZOOM else {}
    for n in ("0", "5", "20"):
        visa[c, n] = z.get(n) or whole[c, f"{n} difettosi, finale"]
rows = []
for c, name in NAMES.items():
    rows.append(name + ("$^{\\ast}$" if c in ZOOM else "") + " & " + " & ".join(f"{v:.1f}" for n in ("0", "5", "20") for v in visa[c, n]) + " \\\\")
mean = {n: np.mean([visa[c, n] for c in NAMES], 0) for n in ("0", "5", "20")}
rows += ["\\midrule", "\\textbf{Mean} & " + " & ".join(f"\\textbf{{{v:.1f}}}" for n in mean for v in mean[n]) + " \\\\"]
write("visa.tex", rows)

# --- VIADUCT
via = {(r["product"], r["method"]): r for r in load("conferma_viaduct")}
FULL = {"0": "0: + ultimo strato e base", "5": "5: + ultimo strato", "20": "20: + ultimo strato"}
prods = list(dict.fromkeys(p for p, _ in via))
rows = []
for p in prods:
    r = via[p, FULL["0"]]
    rows.append(f"{p[3:]} & {r['n_bad_test']}/{r['n_good_test']} & " + " & ".join(f"{100 * via[p, FULL[n]][k]:.1f}" for n in FULL for k in KEYS) + " \\\\")
vm = {n: np.mean([[100 * via[p, FULL[n]][k] for k in KEYS] for p in prods], 0) for n in FULL}
rows += ["\\midrule", "\\textbf{Mean} & & " + " & ".join(f"\\textbf{{{v:.1f}}}" for n in vm for v in vm[n]) + " \\\\"]
write("viaduct.tex", rows)

# --- memory ablation on both datasets
rows = []
for n, old in (("0", "0: attuale (con base)"), ("5", "5: attuale"), ("20", "20: attuale")):
    a = np.mean([[100 * via[p, old][k] for k in KEYS] for p in prods], 0)
    b = vm[n]
    old_visa = {"0": "0 difettosi, memoria+base", "5": "5 difettosi, senza base", "20": "20 difettosi, senza base"}[n]
    va = np.mean([whole[c, old_visa] for c in NAMES], 0)
    vb = np.mean([whole[c, f"{n} difettosi, finale"] for c in NAMES], 0)
    for lab, x, y in (("three blocks", va, a), ("+ last block", vb, b)):
        rows.append(f"{n if lab[0] == 't' else ''} & {lab} & " + " & ".join(f"{v:.1f}" for v in (*x, *y)) + " \\\\")
write("memory.tex", rows)

# --- zoom
rows = []
for c in ZOOM:
    for n in ("0", "20"):
        base = whole[c, {"0": "0 difettosi, memoria+base", "20": "20 difettosi, senza base"}[n]]
        rows.append(f"{NAMES[c]} & {n} & " + " & ".join(f"{v:.1f}" for v in (*base, *visa[c, n])) + " \\\\")
write("zoom.tex", rows)

# --- figure: missed defects, VisA vs VIADUCT
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), gridspec_kw={"width_ratios": [12, 8]}, sharey=True)
for a, keys, get, labels, title in (
        (ax[0], sorted(NAMES, key=lambda c: visa[c, "20"][1]), lambda c, n: visa[c, n][1], lambda c: c, "VisA (development dataset)"),
        (ax[1], sorted(prods, key=lambda p: via[p, FULL["20"]]["missed"]), lambda p, n: 100 * via[p, FULL[n]]["missed"], lambda p: p[3:], "VIADUCT (new products)")):
    for j, n in enumerate(FULL):
        a.bar(np.arange(len(keys)) + (j - 1) * 0.27, [get(k, n) for k in keys], 0.25, color=C[n], label=f"{n if n != '20' else '19-20'} labelled defects")
    a.set_xticks(range(len(keys)), [labels(k) for k in keys], rotation=45, ha="right", fontsize=7.5)
    a.set_title(title, fontsize=9, loc="left")
ax[0].set_ylabel("Missed defective parts (%)")
ax[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "missed.pdf")

# --- figure: report card, estimate against test
card, pts = load("pagella"), []
for r in card:
    p = r["prodotto"]
    real = 100 * via[p, FULL["20"]]["missed"] if p in prods else visa[p, "20"][1]
    fr = 100 * via[p, FULL["20"]]["false_reject"] if p in prods else visa[p, "20"][2]
    lo, hi = (100 * v for v in r["persi_tra"])
    pts.append((100 * len(r["persi"]) / r["difettosi"], lo, hi, real, 100 * len(r["scartati"]) / r["buoni"], fr, p))
P = np.array([q[:6] for q in pts])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3))
ax[0].errorbar(P[:, 3], P[:, 0], yerr=[P[:, 0] - P[:, 1], P[:, 2] - P[:, 0]], fmt="o", ms=4, lw=0.9, color=C["20"], ecolor=C["5"])
ax[1].plot(P[:, 5], P[:, 4], "o", ms=4, color=C["20"])
for a, m, t in ((ax[0], 100, "Missed defective parts (%)"), (ax[1], 55, "Rejected good parts (%)")):
    a.plot([0, m], [0, m], color="#999", lw=0.8, ls="--")
    a.set(xlabel="Held-out test", xlim=(-2, m), ylim=(-2, m))
    a.set_title(t, fontsize=9, loc="left")
ax[0].set_ylabel("Report-card estimate")
fig.tight_layout()
fig.savefig(OUT / "report.pdf")
inside = int(((P[:, 3] >= P[:, 1] - 1e-9) & (P[:, 3] <= P[:, 2] + 1e-9)).sum())
write("card.tex", [f"\\newcommand{{\\cardN}}{{{len(P)}}}", f"\\newcommand{{\\cardInside}}{{{inside}}}",
                   f"\\newcommand{{\\cardCorr}}{{{np.corrcoef(P[:, 0], P[:, 3])[0, 1]:.2f}}}",
                   f"\\newcommand{{\\cardCorrFR}}{{{np.corrcoef(P[:, 4], P[:, 5])[0, 1]:.2f}}}".replace("{-", "{$-$"),
                   f"\\newcommand{{\\cardEstFR}}{{{P[:, 4].min():.0f}--{P[:, 4].max():.0f}}}"])

# --- cross-product fine-tuning: validation on held-out VisA families, test on VIADUCT
dev, dev400, lv = load("lora_sviluppo_150_0.0005"), load("lora_sviluppo_400_0.0005"), load("lora_viaduct")
rng = np.random.default_rng(0)


def diff(x):
    x = np.array(x)
    b = x[rng.integers(len(x), size=(20000, len(x)))].mean(1)
    return f"{x.mean():+.1f} [{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}]".replace("-", "$-$").replace("+", "$+$")


rows = []
for j, k in ((2, "0"), (3, "20")):
    a, b = np.array([r["congelato"][j] for r in dev.values()]), np.array([r["lora"][j] for r in dev.values()])
    rows.append(f"VisA val. & {k} & AUROC & {a.mean():.1f} & {b.mean():.1f} & {diff(b - a)} \\\\")
rows.append("\\midrule")
for k in ("0", "5", "20"):
    for q, lab in zip(KEYS, ("AUROC", "Missed", "Rejected")):
        a, b = (np.array([100 * r[m][k][q] for r in lv]) for m in ("congelato", "lora"))
        rows.append(f"{'VIADUCT' if lab == 'AUROC' else ''} & {k if lab == 'AUROC' else ''} & {lab} & {a.mean():.1f} & {b.mean():.1f} & {diff(b - a)} \\\\")
write("lora_table.tex", rows)
plain = [c for c in NAMES if c not in ZOOM[:2]]  # without the macaroni
m = lambda d, w, cs: np.mean([d[c][w][2] for c in cs])
write("lora.tex", [f"\\newcommand{{\\{n}}}{{{v:.1f}}}" for n, v in (
    ("loraFrozen", m(dev, "congelato", NAMES)), ("loraShort", m(dev, "lora", NAMES)), ("loraLong", m(dev400, "lora", NAMES)),
    ("plainFrozen", m(dev, "congelato", plain)), ("plainShort", m(dev, "lora", plain)), ("plainLong", m(dev400, "lora", plain)))])
fig, ax = plt.subplots(figsize=(3.3, 2.9))
for xs, x0, col in (([(r["congelato"][2], r["lora"][2]) for r in dev.values()], 0, C["5"]),
                    ([(100 * r["congelato"]["0"]["auroc"], 100 * r["lora"]["0"]["auroc"]) for r in lv], 1.6, C["20"])):
    for a, b in xs:
        ax.plot([x0, x0 + 1], [a, b], "-o", ms=3, lw=0.9, color=col, alpha=0.75)
    ax.plot([x0, x0 + 1], np.mean(xs, 0), "-", lw=3, color="#c4472f", zorder=5)
ax.set_xticks([0, 1, 1.6, 2.6], ["frozen", "tuned", "frozen", "tuned"])
ax.set_ylabel("AUROC, no labelled defects")
ax.text(0.5, 102, "VisA, held-out families", ha="center", fontsize=8)
ax.text(2.1, 102, "VIADUCT", ha="center", fontsize=8)
ax.set_ylim(50, 101)
fig.tight_layout()
fig.savefig(OUT / "lora.pdf")

# --- figure: qualitative examples, cropped from the README sheets (labels removed)
S, M = Image.open(ROOT / "docs/esempi.jpg"), Image.open(ROOT / "docs/maccheroni.jpg")
cells = [S.crop((x, y, x + w, y + h)) for x, y, w, h in ((844, 24, 396, 302), (1264, 24, 396, 302), (4, 684, 327, 302), (424, 684, 327, 302), (4, 1014, 412, 274), (424, 1014, 412, 274))]
cells += [M.crop(b) for b in ((0, 435, 640, 862), (648, 435, 1288, 862))]
fig, ax = plt.subplots(2, 4, figsize=(6.9, 2.75))
for a, im in zip(ax.T.ravel(), cells):
    a.imshow(im.resize((400, 300)))
    a.axis("off")
for a, t in zip(ax[0], ("pcb1", "cashew", "capsules", "macaroni")):
    a.set_title(t, fontsize=8)
fig.subplots_adjust(0, 0, 1, 0.93, 0.02, 0.02)
fig.savefig(OUT / "examples.pdf", dpi=200)

print("VisA", {n: v.round(1).tolist() for n, v in mean.items()})
print("VIADUCT", {n: v.round(1).tolist() for n, v in vm.items()})
print((OUT / "card.tex").read_text(), (OUT / "memory.tex").read_text(), (OUT / "zoom.tex").read_text())
