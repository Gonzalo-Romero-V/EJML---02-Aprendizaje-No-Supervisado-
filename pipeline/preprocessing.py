"""Preprocesamiento.

Construye la matriz de features excluyendo `cliente_id` (identificador) y
`arquetipo_real` (etiqueta de referencia del generador, no observable en la
realidad). Expone la versión SIN estandarizar y la versión estandarizada con
`StandardScaler`, para poder demostrar el efecto de la escala sobre K-Means
(requisito del enunciado).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class DatosPreprocesados:
    feature_names: list[str]
    X: np.ndarray              # matriz en escala original
    X_scaled: np.ndarray       # matriz estandarizada (media 0, desv 1)
    scaler: StandardScaler


def matriz_features(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve solo las 9 variables del modelo (sin id ni etiqueta)."""
    return df[config.FEATURES].copy()


def preparar(df: pd.DataFrame) -> DatosPreprocesados:
    """Genera las matrices con y sin estandarización a partir del dataset."""
    X_df = matriz_features(df)
    X = X_df.to_numpy(dtype=float)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    return DatosPreprocesados(
        feature_names=list(X_df.columns),
        X=X,
        X_scaled=X_scaled,
        scaler=scaler,
    )
