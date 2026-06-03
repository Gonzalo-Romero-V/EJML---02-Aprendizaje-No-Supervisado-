"""Análisis exploratorio.

Funciones puras que devuelven tablas o figuras (sin `plt.show()`): estadísticas
descriptivas, detección/tratamiento documentado de atípicos, pair plot, matriz de
correlación y el diagnóstico de escalas que justifica la estandarización previa a
K-Means. El notebook las muestra; `main.py` las persiste en `docs/figuras/`.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config

# Paleta estable por arquetipo (para el pair plot narrativo del EDA).
_ORDEN_ARQ = [config.ARQUETIPOS[k]["nombre"] for k in config.ARQUETIPOS] + ["Anómalo"]


def estadisticas_descriptivas(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen describe() de las 9 variables de comportamiento."""
    return df[config.FEATURES].describe().T


def resumen_escalas(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla media/desviación/rango por variable: evidencia para estandarizar.

    K-Means usa distancia euclídea, dominada por las variables de mayor rango
    (`ticket_promedio_usd`: 5-500) frente a las acotadas (`tasa_abandono_carrito`:
    0-1). Esta tabla cuantifica esa disparidad de escalas.
    """
    f = df[config.FEATURES]
    tabla = pd.DataFrame({
        "media": f.mean(),
        "desv_std": f.std(),
        "min": f.min(),
        "max": f.max(),
    })
    tabla["rango"] = tabla["max"] - tabla["min"]
    return tabla.sort_values("rango", ascending=False)


def detectar_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """Cuenta atípicos por variable según la regla del rango intercuartílico.

    Tratamiento adoptado (documentado): los atípicos se **detectan y reportan**
    pero NO se eliminan, porque la detección de clientes anómalos es un objetivo
    explícito del ejercicio (DBSCAN debe marcarlos como ruido). Los valores ya
    están acotados a su rango contractual en la generación, de modo que no existen
    valores imposibles que corregir.
    """
    filas = {}
    for var in config.FEATURES:
        q1, q3 = df[var].quantile([0.25, 0.75])
        iqr = q3 - q1
        bajo = df[var] < q1 - factor * iqr
        alto = df[var] > q3 + factor * iqr
        n = int((bajo | alto).sum())
        filas[var] = {"n_outliers": n, "pct": round(100 * n / len(df), 2)}
    return pd.DataFrame(filas).T


def fig_pairplot(df: pd.DataFrame, hue: str | None = "arquetipo_real"):
    """Scatter matrix de las 9 variables, coloreada por arquetipo de diseño.

    Permite leer visualmente qué pares de variables separan mejor los grupos
    (p. ej. `dias_desde_ultima_compra` vs `frecuencia_compras_mes`).
    """
    orden = [a for a in _ORDEN_ARQ if a in df[hue].unique()] if hue else None
    g = sns.pairplot(
        df, vars=config.FEATURES, hue=hue, hue_order=orden,
        diag_kind="kde", corner=True, plot_kws={"s": 12, "alpha": 0.5},
        height=1.25,
    )
    g.figure.suptitle("Pair plot de variables de comportamiento", y=1.01)
    return g.figure


def fig_heatmap_correlacion(df: pd.DataFrame):
    """Mapa de calor de correlaciones de Pearson entre las 9 variables."""
    corr = df[config.FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlación entre variables de comportamiento")
    fig.tight_layout()
    return fig


def fig_boxplots_escala(df: pd.DataFrame):
    """Boxplots en escala ORIGINAL: hace visible la disparidad de magnitudes."""
    fig, ax = plt.subplots(figsize=(10, 5))
    df[config.FEATURES].plot.box(ax=ax, vert=True, rot=30)
    ax.set_yscale("log")
    ax.set_title("Dispersión de las variables en escala original (eje log)")
    ax.set_ylabel("valor (escala log)")
    fig.tight_layout()
    return fig
