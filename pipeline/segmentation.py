"""Caracterización y naming de segmentos.

Traduce los clusters de K-Means a segmentos de negocio: medias por cluster en
escala original, heatmap de centroides, asignación de un nombre justificado
estadísticamente (rasgos que distinguen al cluster + arquetipo más cercano) y la
estrategia de marketing asociada. Incluye la validación del resultado contra los
arquetipos de diseño (tabla de concordancia y Rand ajustado).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score

from . import config


def caracterizar(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Media de cada variable por cluster (escala original)."""
    tmp = df[config.FEATURES].copy()
    tmp["cluster"] = labels
    medias = tmp.groupby("cluster").mean()
    medias.index = [f"Cluster {i}" for i in medias.index]
    return medias


def tamanos_cluster(labels: np.ndarray) -> pd.DataFrame:
    """Nº de clientes y porcentaje por cluster."""
    serie = pd.Series(labels).value_counts().sort_index()
    tabla = pd.DataFrame({
        "n_clientes": serie.values,
        "pct": (100 * serie.values / len(labels)).round(1),
    }, index=[f"Cluster {i}" for i in serie.index])
    return tabla


def _referencia_arquetipos() -> pd.DataFrame:
    """Punto medio de banda de cada arquetipo (perfil teórico, escala original)."""
    filas = {}
    for clave, spec in config.ARQUETIPOS.items():
        filas[spec["nombre"]] = {
            var: (lo + hi) / 2 for var, (lo, hi) in spec["bandas"].items()
        }
    return pd.DataFrame(filas).T[config.FEATURES]


def nombrar_segmentos(medias: pd.DataFrame, n_rasgos: int = 3) -> pd.DataFrame:
    """Asigna a cada cluster un nombre de negocio justificado estadísticamente.

    El nombre es el del arquetipo de referencia más cercano (distancia euclídea en
    espacio estandarizado entre el centroide del cluster y el perfil teórico del
    arquetipo). La justificación lista las variables en las que el cluster más se
    desvía de la media global (z-score entre clusters), que es lo que lo distingue.
    """
    # z-score de cada cluster respecto al conjunto de clusters (qué lo distingue).
    z = (medias - medias.mean()) / medias.std(ddof=0).replace(0, 1e-9)

    # Distancia a cada arquetipo en la misma escala estandarizada.
    ref = _referencia_arquetipos()
    mu, sigma = medias.mean(), medias.std(ddof=0).replace(0, 1e-9)
    ref_z = (ref - mu) / sigma

    filas = []
    usados: dict[str, float] = {}
    for cluster in medias.index:
        distancias = ((ref_z - z.loc[cluster]) ** 2).sum(axis=1) ** 0.5
        arquetipo = distancias.idxmin()
        # Rasgos distintivos: mayores |z|, con signo legible.
        top = z.loc[cluster].abs().sort_values(ascending=False).head(n_rasgos).index
        rasgos = ", ".join(
            f"{var} {'alto' if z.loc[cluster, var] > 0 else 'bajo'}" for var in top
        )
        accion = next(s["accion"] for s in config.ARQUETIPOS.values()
                      if s["nombre"] == arquetipo)
        filas.append({
            "segmento": arquetipo,
            "rasgos_distintivos": rasgos,
            "distancia_arquetipo": round(float(distancias.min()), 3),
            "estrategia": accion,
        })
        usados[arquetipo] = usados.get(arquetipo, 0) + 1
    return pd.DataFrame(filas, index=medias.index)


def tabla_resumen(medias: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Tabla ejecutiva: tamaño + nombre + rasgos + estrategia por cluster."""
    tam = tamanos_cluster(labels)
    nombres = nombrar_segmentos(medias)
    return tam.join(nombres)


def concordancia_con_arquetipos(df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Tabla de contingencia cluster × arquetipo_real y Rand ajustado (ARI).

    Mide cuánto recupera K-Means el diseño original (sin haber visto la etiqueta).
    """
    tabla = pd.crosstab(pd.Series(labels, name="cluster"),
                        df["arquetipo_real"])
    ari = adjusted_rand_score(df["arquetipo_real"], labels)
    return tabla, float(ari)


def fig_heatmap_centroides(medias: pd.DataFrame):
    """Heatmap de centroides (variables × clusters), escala original anotada.

    El color usa la media normalizada por variable (z entre clusters) para que sea
    comparable entre variables de distinta magnitud; la anotación muestra el valor
    real en la unidad de cada variable.
    """
    datos = medias.T                                   # variables en filas
    color = datos.sub(datos.mean(axis=1), axis=0).div(
        datos.std(axis=1, ddof=0).replace(0, 1e-9), axis=0)
    fig, ax = plt.subplots(figsize=(1.6 * len(medias) + 3, 6.5))
    sns.heatmap(color, annot=datos, fmt=".1f", cmap="RdYlGn", center=0,
                cbar_kws={"label": "media normalizada por variable (z)"},
                annot_kws={"size": 8}, linewidths=0.5, ax=ax)
    ax.set_title("Heatmap de centroides por cluster (valores en escala original)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig
