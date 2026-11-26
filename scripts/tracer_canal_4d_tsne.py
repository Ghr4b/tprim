#!/usr/bin/env python3
"""Trace les nuages 4D simulés par Octave, sans utiliser leurs classes pour t-SNE."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.io import loadmat
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


def tracer(source, sortie):
    donnees = loadmat(source)
    c = donnees["c"].ravel()
    variances = donnees["variances"].ravel()
    plus = donnees["plus"].ravel().astype(bool)
    nuages = donnees["nuages"].transpose(2, 1, 0)
    couleurs = np.where(plus, "#2676a7", "#c34c43")
    ordre = np.random.default_rng(17).permutation(plus.size)

    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5), facecolor="white")
    canal = " ; ".join(f"{coeff:g}".replace(".", ",") for coeff in c)
    fig.suptitle("Visualisation t-SNE des observations 4D", fontsize=18, fontweight="bold", y=0.975)
    fig.text(0.5, 0.932, f"c = [{canal}]  ·  {plus.size} observations par panneau",
             ha="center", fontsize=11, color="0.30")
    fig.subplots_adjust(left=0.09, right=0.96, top=0.86, bottom=0.16, wspace=0.22, hspace=0.33)

    print("Variance | Voisins de même classe parmi les 10 plus proches en 4D")
    for ax, v, X in zip(axes.flat, variances, nuages):
        # Pas de normalisation par coordonnée : les quatre retards ont la même unité.
        with threadpool_limits(limits=1):
            Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=17,
                     learning_rate="auto", max_iter=1000, n_jobs=1).fit_transform(X)
            voisins = NearestNeighbors(n_neighbors=10).fit(X).kneighbors(return_distance=False)
        meme_classe = np.mean(plus[voisins] == plus[:, None])
        print(f"{v:8.2f} | {100*meme_classe:6.2f} %")

        ax.scatter(*Y[ordre].T, c=couleurs[ordre], s=12, alpha=0.76, edgecolors="none")
        ax.set_title(fr"$\sigma_v^2 = {v:.2f}$".replace(".", "{,}"), fontsize=13, pad=7)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("t-SNE 1", fontsize=10)
        ax.set_ylabel("t-SNE 2", fontsize=10)
        ax.set(xticks=[], yticks=[], facecolor="#f9fafb")
        for spine in ax.spines.values():
            spine.set_color("#c1c8ce")

    fig.legend(handles=[
        Line2D([], [], marker="o", color="#2676a7", linestyle="none", label=r"$E^+$ : $d(n)=+1$"),
        Line2D([], [], marker="o", color="#c34c43", linestyle="none", label=r"$E^-$ : $d(n)=-1$"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.066), ncol=2, frameon=False, fontsize=11)
    fig.text(0.5, 0.045, "Projections calculées séparément : les axes ne sont pas comparables d’un panneau à l’autre.",
             ha="center", fontsize=9, color="0.33")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=200)
    plt.close(fig)
    print(f"Figure enregistrée : {sortie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fichier MAT produit par q1_canal_4d_tsne")
    parser.add_argument("sortie", type=Path, help="Chemin du PNG à enregistrer")
    args = parser.parse_args()
    tracer(args.source, args.sortie)
