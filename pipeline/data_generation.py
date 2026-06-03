"""Generación del dataset sintético por arquetipos.

Regla OBLIGATORIA del enunciado: el dataset NO es aleatorio puro. Se diseñan
cuatro arquetipos de cliente con comportamientos coherentes (definidos en
`config.ARQUETIPOS`) y se muestrea cada cliente de la banda de su arquetipo más
ruido gaussiano, de modo que los grupos existan pero NO sean perfectamente
separables. Se inyecta además un ~3 % de clientes anómalos (combinaciones
incoherentes) para que DBSCAN tenga "ruido" real que detectar.

`cliente_id` es identificador (no entra al modelo). `arquetipo_real` es la
etiqueta verdadera del generador: NO se usa para clusterizar, se conserva solo
como referencia para validar a posteriori cuántos segmentos recupera K-Means.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# Documentación legible de la lógica de generación (para el informe).
REGLAS_COHERENCIA = [
    "Investigador Recurrente: navega muchas horas y explora muchas categorías con "
    "alta tasa de abandono de carrito, pero compra con frecuencia baja-media; "
    "compara mucho antes de decidir.",
    "Comprador Eficiente: compra seguido, con ticket medio-alto y recencia baja, "
    "navegando poco y con abandono de carrito casi nulo; sabe lo que quiere.",
    "Cliente en Fuga: recencia muy alta (150-360 días) con frecuencia y navegación "
    "muy bajas; antes activo, hoy alejándose de la plataforma.",
    "Comprador Disconforme: número de devoluciones muy alto pese a comprar y navegar "
    "de forma activa; dificultad para encontrar el producto adecuado.",
    "Cada cliente se muestrea de la banda de su arquetipo más ruido gaussiano "
    "(σ = 28 % del ancho de banda), de modo que los segmentos se solapan y NO son "
    "perfectamente separables.",
    "Se inyecta ~3 % de clientes anómalos con combinaciones incoherentes (p. ej. "
    "ticket extremo con muchísimas devoluciones y abandono total) como ruido para DBSCAN.",
]


def _muestrear_arquetipo(clave: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Muestrea ``n`` clientes del arquetipo ``clave`` (banda + ruido gaussiano)."""
    spec = config.ARQUETIPOS[clave]
    columnas = {}
    for var in config.FEATURES:
        lo, hi = spec["bandas"][var]
        base = rng.uniform(lo, hi, size=n)
        ruido = rng.normal(0.0, config.RUIDO_FRAC * (hi - lo), size=n)
        columnas[var] = base + ruido
    df = pd.DataFrame(columnas)
    df["arquetipo_real"] = spec["nombre"]
    return df


def _generar_outliers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Clientes anómalos: combinaciones extremas/incoherentes para DBSCAN.

    Cada variable se empuja a un extremo (mínimo o máximo del rango contractual)
    de forma independiente, produciendo perfiles que no encajan en ningún
    arquetipo (p. ej. máxima frecuencia con máxima recencia, algo imposible en un
    cliente real).
    """
    columnas = {}
    for var in config.FEATURES:
        lo, hi = config.RANGOS[var]
        # 50/50 pegado al mínimo o al máximo, con un pequeño jitter hacia adentro.
        al_maximo = rng.random(n) < 0.5
        jitter = rng.uniform(0.0, 0.12, size=n) * (hi - lo)
        columnas[var] = np.where(al_maximo, hi - jitter, lo + jitter)
    df = pd.DataFrame(columnas)
    df["arquetipo_real"] = "Anómalo"
    return df


def _redondear_y_clipar(df: pd.DataFrame) -> pd.DataFrame:
    """Clipa cada variable a su rango contractual y aplica el tipo/redondeo."""
    for var in config.FEATURES:
        lo, hi = config.RANGOS[var]
        valores = df[var].clip(lo, hi)
        if var in config.VARIABLES_ENTERAS:
            df[var] = np.rint(valores).astype(int)
        else:
            df[var] = valores.round(config.DECIMALES[var])
    return df


def generar_dataset(n: int = config.N_REGISTROS,
                    seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Devuelve un DataFrame de ``n`` clientes generado por arquetipos."""
    rng = np.random.default_rng(seed)

    n_outliers = max(1, round(n * config.PROP_OUTLIERS))
    n_normales = n - n_outliers

    # Reparto de los registros normales según la proporción de cada arquetipo.
    claves = list(config.ARQUETIPOS)
    props = np.array([config.ARQUETIPOS[k]["proporcion"] for k in claves], dtype=float)
    props /= props.sum()
    tamaños = np.floor(props * n_normales).astype(int)
    tamaños[-1] += n_normales - tamaños.sum()  # ajustar el redondeo en el último

    partes = [_muestrear_arquetipo(k, int(m), rng)
              for k, m in zip(claves, tamaños)]
    partes.append(_generar_outliers(n_outliers, rng))

    df = pd.concat(partes, ignore_index=True)
    df = _redondear_y_clipar(df)

    # Mezclar y asignar identificador único (no usado en el modelo).
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, config.ID_COL, [f"C{idx:04d}" for idx in range(1, len(df) + 1)])

    validar_rangos(df)
    return df


def validar_rangos(df: pd.DataFrame) -> None:
    """Falla ruidoso si alguna variable sale de su rango contractual."""
    for col, (lo, hi) in config.RANGOS.items():
        vmin, vmax = df[col].min(), df[col].max()
        if vmin < lo or vmax > hi:
            raise ValueError(
                f"Columna '{col}' fuera de rango [{lo}, {hi}]: observado [{vmin}, {vmax}]"
            )


def guardar_dataset(df: pd.DataFrame, ruta=config.DATASET_CSV) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8")
