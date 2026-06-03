"""Reducción dimensional con PCA.

Proyecta la matriz estandarizada (9 variables) a 2 componentes para visualizar
los clusters y el ruido de DBSCAN en el plano, informando siempre el % de
varianza explicada (la fiabilidad de la vista 2D).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config


def ajustar_pca(X_scaled: np.ndarray, n_componentes: int = 2) -> tuple[PCA, np.ndarray]:
    """Ajusta PCA y devuelve el modelo y las coordenadas proyectadas."""
    pca = PCA(n_components=n_componentes, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    return pca, coords


def varianza_explicada(pca: PCA) -> pd.Series:
    """Proporción de varianza por componente + total acumulado."""
    ratios = pca.explained_variance_ratio_
    s = pd.Series(ratios, index=[f"PC{i+1}" for i in range(len(ratios))],
                  name="varianza_explicada")
    return s


def _scatter(ax, coords, labels, titulo, pca, *, ruido=False):
    etiquetas = sorted(set(labels))
    cmap = plt.get_cmap("tab10")
    for i, lab in enumerate(etiquetas):
        masc = labels == lab
        if ruido and lab == -1:
            ax.scatter(coords[masc, 0], coords[masc, 1], c="black", marker="x",
                       s=28, label="ruido (anomalía)", alpha=0.8)
        else:
            ax.scatter(coords[masc, 0], coords[masc, 1], color=cmap(i % 10),
                       s=16, alpha=0.6, label=f"Cluster {lab}")
    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% var.)")
    ax.set_title(titulo)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)


def fig_pca_kmeans(coords: np.ndarray, labels: np.ndarray, pca: PCA):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    total = pca.explained_variance_ratio_[:2].sum() * 100
    _scatter(ax, coords, labels, f"Clusters K-Means en PCA 2D ({total:.1f}% var. total)",
             pca)
    fig.tight_layout()
    return fig


def fig_pca_dbscan(coords: np.ndarray, labels: np.ndarray, pca: PCA):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    total = pca.explained_variance_ratio_[:2].sum() * 100
    _scatter(ax, coords, labels, f"DBSCAN en PCA 2D: clusters y ruido ({total:.1f}% var.)",
             pca, ruido=True)
    fig.tight_layout()
    return fig
