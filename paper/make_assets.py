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

# --- few-shot comparison: equal pieces as references for each other, VisA (development) and MVTec AD 2 (confirmation)
SYS = ("LoupeAD", "pieces, references only", "pieces with peers", "final")
fs = {d: load(f"sota_{d}") for d in ("visa", "ad2")}
cell = lambda d, c, k, m, q=0: np.array([fs[d][c][f"{k},{s}"][m][q] for s in range(3)])      # one value per draw
active = {d: [c for c, o in fs[d].items() if any(v["active"] for e, v in o.items() if e.startswith("4,"))] for d in fs}
over = lambda d, cs, k, m, q=0: np.mean([cell(d, c, k, m, q) for c in cs], 0)                # mean over products, per draw
pm = lambda v: f"{v.mean():.1f}\\,$\\pm$\\,{v.std(ddof=1):.1f}"
tex = lambda c: c.replace("_", "\\_")
rows = []
for d, title in (("visa", "VisA (development)"), ("ad2", "MVTec AD 2 (confirmation)")):
    rows.append(("\\midrule " if rows else "") + f"\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}}\\\\")
    for cs, name in [([c], tex(c)) for c in active[d]] + [(active[d], "Mean, rule active"), (list(fs[d]), f"Mean, all {len(fs[d])}")]:
        v = [over(d, cs, 4, m).mean() for m in SYS] + [over(d, cs, 4, m, q).mean() for q in (2, 3) for m in ("LoupeAD", "final")]
        if len(cs) == len(fs[d]):
            v[1:3] = [None, None]
        rows.append(name + " & " + " & ".join("--" if x is None else f"{x:.1f}" for x in v) + " \\\\")
write("peers.tex", rows)
write("sota.tex", [f"{n} & " + " & ".join(pm(over("visa", fs["visa"], k, m)) for k in (1, 2, 4)) + " \\\\" for n, m in (("LoupeAD, our run", "LoupeAD"), ("\\textbf{Peers + LoupeAD}", "final"))])
gain = {d: over(d, active[d], 4, "final") - over(d, active[d], 4, "LoupeAD") for d in fs}
write("sota_macros.tex", [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v in (
    ("visaOurs", f"{over('visa', fs['visa'], 4, 'final').mean():.1f}"), ("visaLoupe", f"{over('visa', fs['visa'], 4, 'LoupeAD').mean():.1f}"),
    *((f"{d.replace('2', 'two')}{a}", f"{over(d, active[d], 4, m).mean():.1f}") for d in fs for a, m in zip(("ActLoupe", "ActRefs", "ActPeers", "ActFinal"), SYS)),
    ("adtwoOurs", f"{over('ad2', fs['ad2'], 4, 'final').mean():.1f}"), ("adtwoLoupe", f"{over('ad2', fs['ad2'], 4, 'LoupeAD').mean():.1f}"))])
print("rule active:", active, "gain over LoupeAD:", {d: (g.mean().round(2), g.std(ddof=1).round(2)) for d, g in gain.items()})
print((OUT / "peers.tex").read_text(), (OUT / "sota.tex").read_text(), (OUT / "sota_macros.tex").read_text())

# published VisA results, copied from the papers named in results/published_visa.json
pub = {k: v for k, v in load("published_visa").items() if k[0] != "_"}
write("published.tex", [f"{n}~\\citep{{{v['cite']}}} & " + " & ".join(f"{a:.1f}\\,$\\pm$\\,{b:.1f}" for a, b in zip(v["auroc"], v["sd"])) + " \\\\" for n, v in pub.items()])
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
fig, ax = plt.subplots(figsize=(3.3, 2.7))
ours, lo = ([over("visa", fs["visa"], k, m).mean() for k in (1, 2, 4)] for m in ("final", "LoupeAD"))
for n, v in pub.items():
    ax.plot([0, 1, 2], v["auroc"], "-o", ms=3, lw=1, color=GREY, alpha=0.75)
ax.plot([0, 1, 2], lo, "-o", ms=5, lw=1.8, color=ORANGE, mec="white")
ax.plot([0, 1, 2], ours, "-o", ms=5, lw=2, color=BLUE, mec="white", zorder=5)
ends = sorted([(v["auroc"][2], n, "#555") for n, v in pub.items()] + [(lo[2], "LoupeAD, our run", "#111"), (ours[2], "Peers + LoupeAD", "#111")])
at = -1e9
for y, n, c in ends:                                                     # labels at the right end, at least 0.62 points apart
    at = max(y, at + 0.62)
    ax.annotate(n, (2, y), (2.16, at), fontsize=7, color=c, va="center", weight="bold" if n.startswith("Peers") else "normal", arrowprops=dict(arrowstyle="-", lw=0.4, color="#bbb"))
ax.set_xticks([0, 1, 2], ["1", "2", "4"])
ax.set(xlim=(-0.1, 3.35), xlabel="Good reference photos", ylabel="Image AUROC on VisA (%)")
ax.xaxis.set_label_coords(0.3, -0.13)
ax.spines["bottom"].set_bounds(0, 2)
ax.grid(axis="y", lw=0.4, color="#e5e5e5")
fig.tight_layout()
fig.savefig(OUT / "sota.pdf")



def gains(name, panels, label):
    """panels: [(title, {product: (LoupeAD draws, our draws)})]; one line per product, LoupeAD against ours."""
    n = [len(p) for _, p in panels]
    fig, ax = plt.subplots(len(n), 1, figsize=(3.3, 0.9 + 0.27 * sum(n)), sharex=True, gridspec_kw={"height_ratios": n})
    for a, (t, p) in zip(ax, panels):
        cs = sorted(p, key=lambda c: p[c][1].mean())
        for i, c in enumerate(cs):
            x, y = p[c]
            a.plot([x.mean(), y.mean()], [i, i], "-", lw=1.5, color="#c9c9c9", zorder=1)
            for v, col in ((x, ORANGE), (y, BLUE)):
                a.plot(v, [i] * 3, "|", ms=5, mew=0.8, color=col, alpha=0.7)
                a.plot(v.mean(), i, "o", ms=6, color=col, mec="white", zorder=3)
        a.set_yticks(range(len(cs)), cs)
        a.set_ylim(-0.6, len(cs) - 0.4)
        a.set_title(t, fontsize=8.5, loc="left")
        a.grid(axis="x", lw=0.4, color="#e5e5e5")
    ax[-1].set_xlabel("Image AUROC (%), 4 good photos")
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=c, mec="white") for c in (ORANGE, BLUE)], ["LoupeAD", label], loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / name)


gains("gain.pdf", [(t, {c: (cell(d, c, 4, "LoupeAD"), cell(d, c, 4, "final")) for c in active[d]}) for d, t in (("visa", "VisA (development)"), ("ad2", "MVTec AD 2 (confirmation)"))], "Peers + LoupeAD")

# position comparison on rigid parts: VisA boards (development), Real-IAD (confirmation)
RIG = ("LoupeAD", "aligned", "final")
rig = {d: load(f"rigid_{d}") for d in ("visa", "realiad")}
rc = lambda d, c, k, m, q=0: np.array([rig[d][c][f"{k},{s}"][m][q] for s in range(3)])
rows = []
for d, title in (("visa", "VisA (development)"), ("realiad", "Real-IAD (confirmation)")):
    rows.append(("\\midrule " if rows else "") + f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}}\\\\")
    for cs, name in [([c], tex(c)) for c in rig[d]] + [(list(rig[d]), f"Mean of {len(rig[d])}")]:
        v = [np.mean([rc(d, c, 4, m) for c in cs]) for m in RIG] + [np.mean([rc(d, c, 4, m, q) for c in cs]) for q in (2, 3) for m in ("LoupeAD", "final")]
        rows.append(name + " & " + " & ".join(f"{x:.1f}" for x in v) + " \\\\")
write("rigid.tex", rows)
gains("rigid.pdf", [(t, {c: (rc(d, c, 4, "LoupeAD"), rc(d, c, 4, "final")) for c in rig[d]}) for d, t in (("visa", "VisA (development)"), ("realiad", "Real-IAD (confirmation)"))], "Position + LoupeAD")
both = {k: np.mean([rc("visa", c, k, "final") if c in rig["visa"] else cell("visa", c, k, "final") for c in fs["visa"]], 0) for k in (1, 2, 4)}
write("sota_all.tex", ["Peers + position + LoupeAD & " + " & ".join(pm(v) for v in both.values()) + " \\\\"])
rm = lambda d, m, k=4: f"{np.mean([rc(d, c, k, m) for c in rig[d]]):.1f}"
write("rigid_macros.tex", [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v in (
    *((f"{a}{b}", rm(d, m)) for d, a in (("visa", "board"), ("realiad", "iad")) for m, b in zip(RIG, ("Loupe", "Alone", "Final"))),
    ("iadLoupeOne", rm("realiad", "LoupeAD", 1)), ("iadFinalOne", rm("realiad", "final", 1)),
    *((f"visaAll{w}", f"{both[k].mean():.1f}") for k, w in ((1, "One"), (2, "Two"), (4, "Four"))))])
print((OUT / "rigid.tex").read_text(), (OUT / "rigid_macros.tex").read_text(), (OUT / "sota_all.tex").read_text())
d = np.mean([rc("realiad", c, 4, "final") - rc("realiad", c, 4, "LoupeAD") for c in rig["realiad"]], 0)
print("Real-IAD difference per draw", d.round(2), "without switch", np.mean([rc("realiad", c, 4, "final").mean() - rc("realiad", c, 4, "LoupeAD").mean() for c in rig["realiad"] if c != "switch"]).round(2))

# method illustration: one photo, distance to the references alone and with the peers
z = np.load(ROOT / "results/figure_peers.npz")
pid = next(k for k in z.files if k.endswith("_refs"))[:-5]
maps = [z[pid + "_refs"], np.minimum(z[pid + "_refs"], z[pid + "_peers"])]
score = lambda m: np.sort(m.reshape(len(m), -1), 1)[:, -max(1, round(0.01 * m[0].size)):].mean(1)
fig, ax = plt.subplots(3, 4, figsize=(3.3, 2.95))
for j in range(4):
    ax[0, j].imshow(z[pid + "_crops"][j])
    for r, (m, t) in enumerate(zip(maps, z["thresholds"]), 1):
        im = ax[r, j].imshow(m[j], vmin=0, vmax=0.3, cmap="Blues")
        s = score(m)
        ax[r, j].set_xlabel(f"{s[j] / t:.2f}", fontsize=7.5, labelpad=2, weight="bold" if j == s.argmax() else "normal")
for a in ax.ravel():
    a.set(xticks=[], yticks=[])
    for q in a.spines.values():
        q.set(visible=True, lw=0.4, color="#bbb")
for a, t in zip(ax[:, 0], ("Pieces", "References", "References\n+ peers")):
    a.set_ylabel(t, fontsize=7.5)
fig.subplots_adjust(0.11, 0.06, 0.86, 0.99, 0.05, 0.16)
cb = fig.colorbar(im, cax=fig.add_axes([0.88, 0.06, 0.02, 0.6]), ticks=[0, 0.1, 0.2, 0.3])
cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(0.4)
fig.savefig(OUT / "peers.pdf", dpi=250)
print("illustration:", [(score(m) / t).round(2).tolist() for m, t in zip(maps, z["thresholds"])])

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
