"""Clustering: K-Means y DBSCAN.

K-Means: curva del codo (inercia) y Silhouette sobre el rango de k, más la
comparación de Silhouette con vs sin estandarización que exige el enunciado.
DBSCAN: barrido de combinaciones `eps`/`min_samples` con conteo de clusters y
ruido, y selección de la mejor configuración. Funciones puras: devuelven datos o
figuras, nunca muestran.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

# Combinaciones de DBSCAN a evaluar (≥3 exigidas). `eps` en unidades de la matriz
# estandarizada (desviaciones estándar); en 9 dimensiones las distancias crecen,
# por eso se exploran valores relativamente amplios.
DBSCAN_COMBOS: list[tuple[float, int]] = [
    (1.0, 5),
    (1.2, 5),
    (1.5, 5),
    (2.0, 5),
    (2.0, 10),
    (2.5, 10),
    (3.0, 10),
    (2.5, 15),
]


# ── K-Means ──────────────────────────────────────────────────────────────────
def inercia_por_k(X: np.ndarray) -> pd.Series:
    """Inercia (suma de distancias intra-cluster) para cada k del rango."""
    valores = {}
    for k in config.K_RANGE:
        km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
        km.fit(X)
        valores[k] = km.inertia_
    return pd.Series(valores, name="inercia")


def silhouette_por_k(X: np.ndarray) -> pd.Series:
    """Silhouette Score promedio para cada k del rango (sobre la matriz dada)."""
    valores = {}
    for k in config.K_RANGE:
        km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        valores[k] = silhouette_score(X, labels)
    return pd.Series(valores, name="silhouette")


def sugerir_k(silhouette: pd.Series) -> int:
    """k con mayor Silhouette (desempata el codo cuando es ambiguo)."""
    return int(silhouette.idxmax())


def comparar_estandarizacion(X: np.ndarray, X_scaled: np.ndarray, k: int) -> pd.Series:
    """Silhouette del mismo k con datos crudos vs estandarizados.

    Evidencia directa del requisito: sin estandarizar, `ticket_promedio_usd`
    (rango 5-500) domina la distancia euclídea y degrada la estructura de grupos.
    """
    km_raw = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
    km_std = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
    sil_raw = silhouette_score(X, km_raw.fit_predict(X))
    sil_std = silhouette_score(X_scaled, km_std.fit_predict(X_scaled))
    return pd.Series({"sin_estandarizar": sil_raw, "estandarizado": sil_std},
                     name="silhouette")


def entrenar_kmeans(X_scaled: np.ndarray, k: int) -> tuple[KMeans, np.ndarray]:
    """Ajusta K-Means con el k elegido; devuelve modelo y etiquetas."""
    km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    return km, labels


def centroides_escala_original(km: KMeans, scaler: StandardScaler,
                               feature_names: list[str]) -> pd.DataFrame:
    """Centroides de K-Means devueltos a la escala original (interpretables)."""
    centros = scaler.inverse_transform(km.cluster_centers_)
    idx = [f"Cluster {i}" for i in range(centros.shape[0])]
    return pd.DataFrame(centros, columns=feature_names, index=idx)


# ── DBSCAN ───────────────────────────────────────────────────────────────────
def _resumen_dbscan(labels: np.ndarray, X: np.ndarray) -> dict:
    etiquetas = set(labels)
    n_clusters = len(etiquetas - {-1})
    n_ruido = int(np.sum(labels == -1))
    sil = np.nan
    # Silhouette solo tiene sentido con ≥2 clusters y sobre puntos no-ruido.
    no_ruido = labels != -1
    if n_clusters >= 2 and no_ruido.sum() > n_clusters:
        sil = silhouette_score(X[no_ruido], labels[no_ruido])
    return {
        "n_clusters": n_clusters,
        "n_ruido": n_ruido,
        "pct_ruido": round(100 * n_ruido / len(labels), 2),
        "silhouette": sil,
    }


def barrido_dbscan(X_scaled: np.ndarray,
                   combos: list[tuple[float, int]] = DBSCAN_COMBOS) -> pd.DataFrame:
    """Evalúa cada (eps, min_samples): nº de clusters, ruido y Silhouette."""
    filas = []
    for eps, min_samples in combos:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
        fila = {"eps": eps, "min_samples": min_samples}
        fila.update(_resumen_dbscan(labels, X_scaled))
        filas.append(fila)
    return pd.DataFrame(filas)


def mejor_dbscan(tabla: pd.DataFrame) -> pd.Series:
    """Mejor configuración: mayor Silhouette entre las que hallan ≥2 clusters
    y dejan algo de ruido pero no demasiado (0 < %ruido < 40)."""
    cand = tabla[(tabla["n_clusters"] >= 2) &
                 (tabla["pct_ruido"] > 0) &
                 (tabla["pct_ruido"] < 40)].copy()
    if cand.empty:                       # respaldo: la de mayor silhouette válida
        cand = tabla[tabla["silhouette"].notna()].copy()
    return cand.sort_values("silhouette", ascending=False).iloc[0]


def entrenar_dbscan(X_scaled: np.ndarray, eps: float,
                    min_samples: int) -> tuple[DBSCAN, np.ndarray]:
    """Ajusta DBSCAN con la configuración dada; devuelve modelo y etiquetas."""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)
    return db, labels


# ── Figuras ──────────────────────────────────────────────────────────────────
def fig_codo(inercia: pd.Series):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(inercia.index, inercia.values, "o-", color="#2c7fb8")
    ax.set_xlabel("número de clusters (k)")
    ax.set_ylabel("inercia")
    ax.set_title("Método del codo (K-Means)")
    ax.set_xticks(list(inercia.index))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_silhouette(silhouette: pd.Series, k_elegido: int | None = None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(silhouette.index, silhouette.values, "o-", color="#31a354")
    if k_elegido is not None:
        ax.axvline(k_elegido, ls="--", color="#d95f0e",
                   label=f"k elegido = {k_elegido}")
        ax.legend()
    ax.set_xlabel("número de clusters (k)")
    ax.set_ylabel("Silhouette Score promedio")
    ax.set_title("Silhouette por k (K-Means)")
    ax.set_xticks(list(silhouette.index))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_comparacion_estandarizacion(comparacion: pd.Series):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    colores = ["#de2d26", "#31a354"]
    barras = ax.bar(comparacion.index, comparacion.values, color=colores, width=0.6)
    ax.bar_label(barras, fmt="%.3f", padding=3)
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Efecto de la estandarización sobre K-Means")
    ax.set_ylim(0, max(comparacion.values) * 1.25)
    fig.tight_layout()
    return fig
