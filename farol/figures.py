"""Reproduction des graphiques du rapport avec Matplotlib et NumPy."""

import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK = "#25323A"
SLATE = "#697F82"
UMBER = "#826952"
LIGHT = "#E1E3E1"
GRAY = "#465055"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LIGHT,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def sauver(fig, destination):
    fig.savefig(destination, dpi=270, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def points(d, out):
    pol = np.array(list(d["variantes"]["principal"]["controle"]["profils"][0]), dtype=int)
    fig, ax = plt.subplots(1, 2, figsize=(6.55, 2.62))
    for j, (titre, c) in enumerate([("Green light", "#536D64"), ("Red light", "#876259")]):
        oui = (pol & (1 << j)) != 0
        i = np.arange(100)
        ax[j].scatter(
            i % 10, -(i // 10), color=np.where(oui, c, LIGHT), s=np.where(oui, 69, 40), lw=0
        )
        ax[j].set(xlim=(-0.5, 9.5), ylim=(-9.6, 0.6))
        ax[j].set_title(titre + ", " + str(oui.sum()) + " guests", fontsize=11, color=c)
        ax[j].set_aspect("equal")
        ax[j].axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.3)
    sauver(fig, out / "clients.png")


def trajectoires(dossier, out):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    sources = [
        ("principal/public_2", "Public cue", SLATE, "-"),
        ("signal/lecture_05", "5% error rate", UMBER, "--"),
        ("principal/prive_2", "Private cues", INK, ":"),
    ]
    for fichier, legende, c, style in sources:
        avec = dossier / (fichier + ".npz")
        with np.load(avec, allow_pickle=False) as archive:
            a = archive["affluence"].astype(float)
        portions = np.array_split(a, min(40, len(a)))
        x = np.cumsum([len(v) for v in portions])
        ax.plot(
            x, [np.abs(v - 60).mean() for v in portions], label=legende, color=c, lw=1.85, ls=style
        )
    ax.set_xlim(0, len(a))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training night")
    ax.grid(axis="y", color=LIGHT, lw=0.7)
    ax.tick_params(length=0, pad=6)
    ax.text(
        0,
        1.04,
        "Mean absolute distance from 60 guests",
        transform=ax.transAxes,
        color=INK,
        weight="bold",
        size=10.6,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=3, fontsize=9.7)
    sauver(fig, out / "apprentissage.png")


def distribution(d, out):
    cinq = next(v for v in d["signal"] if v["pourcent"] == 5)
    # Les deux classes extrêmes englobent la totalité des queues.
    x = np.arange(52, 67)
    fig, ax = plt.subplots(figsize=(6.6, 2.60))
    ax.axvspan(60.5, 66.5, color="#F1EFEB", zorder=-2)
    for decalage, mode, legende, c in [
        (-0.2, "fixe", "Trained without errors", INK),
        (0.2, "appris", "Trained with 5% errors", SLATE),
    ]:
        law = np.asarray(cinq[mode]["loi"])
        bins = np.r_[law[:53].sum(), law[53:66], law[66:].sum()]
        ax.bar(x + decalage, bins * 100, width=0.38, color=c, label=legende)
    ax.set_xlim(51.5, 66.5)
    ax.set_xticks(x, ["≤52", *map(str, x[1:-1]), "≥66"], fontsize=9.6)
    ax.set_ylim(0, max(32, ax.get_ylim()[1]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda u, _: f"{u:.0f}%"))
    ax.set_xlabel("Number of guests")
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="y", color=LIGHT, lw=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=9.3)
    ax.text(63.6, ax.get_ylim()[1] * 0.82, "Over 60 guests", ha="center", color=UMBER, fontsize=9.7)
    sauver(fig, out / "affluence.png")


def erreurs(d, out, file):
    # Le protocole complet fournit les intervalles par graine en plus des points.
    bands = {}
    if file is not None:
        with file.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["rate"]), row["training"], row["measure"])
                if key in bands:
                    raise ValueError("Duplicate interval.")
                bands[key] = [float(row[k]) for k in ("mean", "low", "high")]
        if len(bands) != 4 * len(d["signal"]):
            raise ValueError("Incomplete interval table.")
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.55))
    for j, (cle, titre) in enumerate(
        (("gain_moyen", "Mean payoff per person"), ("jamais", "People who never attend"))
    ):
        a = ax[j]
        x = np.arange(len(d["signal"]))
        for mode, legende, c, style in [
            ("fixe", "Trained without errors", INK, "o"),
            ("appris", "Trained at each error rate", SLATE, "s"),
        ]:
            y = np.array([b[mode][cle] for b in d["signal"]])
            err = None
            if bands:
                mean, low, high = np.array([bands[b["pourcent"], mode, cle] for b in d["signal"]]).T
                if not np.allclose(y, mean, atol=1e-10, rtol=0):
                    raise ArithmeticError("Figure 4 uses incorrect means.")
                err = np.maximum(0, [mean - low, high - mean])
            a.errorbar(
                x + (-0.14 if mode == "fixe" else 0.14),
                y,
                yerr=err,
                fmt=style,
                color=c,
                elinewidth=1.0,
                capsize=3,
                capthick=1.0,
                label=legende,
                ms=4.2,
                markerfacecolor="white",
                markeredgewidth=1.15,
            )
        a.set_xticks(x, [f"{b['pourcent']}%" for b in d["signal"]], fontsize=8.8)
        a.set_ylim(bottom=0)
        a.set_title(titre, fontsize=10.3, loc="left", pad=8)
        a.grid(axis="both", color=LIGHT, lw=0.7)
        a.tick_params(length=0, pad=4)
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    fig.subplots_adjust(wspace=0.30)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        fontsize=9.3,
    )
    sauver(fig, out / "risque.png")


def export(root):
    data = root / "resultats"
    out = root / "figures"
    out.mkdir()
    d = json.loads((data / "donnees.json").read_text(encoding="utf-8"))
    points(d, out)
    trajectoires(data, out)
    distribution(d, out)
    erreurs(d, out, root / "incentives/figure4.csv")
