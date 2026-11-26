#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure Q1 du TP3 : points non bruités des classes E+ et E-.

Cas étudié : M = 2, P = 2, c = [1 ; 0,5].
La matrice de convolution CC et les points sont calculés par énumération,
sans valeurs codées en dur (hormis les paramètres du canal).
"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Dossier de sortie : figures/ à la racine du projet, indépendant du répertoire courant
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Paramètres du problème
# ----------------------------------------------------------------------
c = np.array([1.0, 0.5])     # coefficients de la réponse impulsionnelle
M = len(c)                   # longueur du canal
P = 2                        # dimension de l'observation

# ----------------------------------------------------------------------
# Matrice de convolution CC (P lignes, M + P - 1 colonnes)
# ----------------------------------------------------------------------
L = M + P - 1
CC = np.zeros((P, L))
for i in range(P):
    CC[i, i:i + M] = c

# ----------------------------------------------------------------------
# Énumération de tous les motifs de symboles et calcul des points
# ----------------------------------------------------------------------
points = {+1: [], -1: []}
for bits in itertools.product([-1, +1], repeat=L):
    D = np.array(bits, dtype=float)
    x = CC @ D
    points[int(D[0])].append(x)

x_plus = np.array(points[+1])
x_minus = np.array(points[-1])


def fr(v):
    """Format décimal à la française (virgule)."""
    return f"{v:.1f}".replace(".", ",")


# ----------------------------------------------------------------------
# Style général
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "axes.edgecolor": "0.3",
    "axes.linewidth": 0.9,
})

BLEU = "#1f4e79"
ROUGE = "#c0392b"
GRIS = "0.45"

fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor="white")

# Bandes de fond très légères pour distinguer les deux demi-plans
ax.axvspan(-2.2, 0.0, color=ROUGE, alpha=0.045, zorder=0)
ax.axvspan(0.0, 2.2, color=BLEU, alpha=0.045, zorder=0)

# Points de la classe E+ : marqueurs "+"
ax.scatter(x_plus[:, 0], x_plus[:, 1],
           marker="+", s=230, linewidths=2.8, color=BLEU, zorder=4)

# Points de la classe E- : marqueurs "o" non remplis
ax.scatter(x_minus[:, 0], x_minus[:, 1],
           marker="o", s=120, linewidths=2.2,
           facecolors="none", edgecolors=ROUGE, zorder=4)

# Étiquettes des coordonnées : on les place vers l'intérieur du graphique
for x, y in x_plus:
    dx, ha = (-8, "right") if x > 1.0 else (8, "left")
    ax.annotate(f"({fr(x)} ; {fr(y)})", xy=(x, y),
                xytext=(dx, 0), textcoords="offset points",
                ha=ha, va="center", fontsize=8.5, color=BLEU, alpha=0.9)
for x, y in x_minus:
    dx, ha = (8, "left") if x < -1.0 else (-8, "right")
    ax.annotate(f"({fr(x)} ; {fr(y)})", xy=(x, y),
                xytext=(dx, 0), textcoords="offset points",
                ha=ha, va="center", fontsize=8.5, color=ROUGE, alpha=0.9)

# Noms des demi-plans
ax.text(-0.25, 1.92, "Classe $E^-$\n$d(n)=-1$", ha="right", va="top",
        fontsize=11, color=ROUGE, linespacing=1.35)
ax.text(0.25, 1.92, "Classe $E^+$\n$d(n)=+1$", ha="left", va="top",
        fontsize=11, color=BLEU, linespacing=1.35)

# Légende personnalisée
legend_handles = [
    Line2D([0], [0], marker="+", color=BLEU, linestyle="None",
           markersize=13, markeredgewidth=2.6, label="$E^+$ : $d(n)=+1$"),
    Line2D([0], [0], marker="o", color=ROUGE, linestyle="None",
           markersize=9, markerfacecolor="none", markeredgewidth=2.0,
           label="$E^-$ : $d(n)=-1$"),
]
ax.legend(handles=legend_handles, loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False,
          handletextpad=0.5, columnspacing=1.8)

# Axes
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.0, 2.0)
ax.set_aspect("equal", adjustable="box")
ax.set_xticks(np.arange(-2, 2.01, 0.5))
ax.set_yticks(np.arange(-2, 2.01, 0.5))
ax.set_xlabel("$x(n)$")
ax.set_ylabel("$x(n-1)$")
ax.set_title("Points non bruités des deux classes\n"
             "$M=2$, $P=2$, $c=[1\\,;\\,0{,}5]$", pad=14)

ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="0.78")
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
out = FIG_DIR / "q1_classes_v2.png"
fig.savefig(out, dpi=220, bbox_inches="tight")
print(f"Figure enregistrée : {out}")
