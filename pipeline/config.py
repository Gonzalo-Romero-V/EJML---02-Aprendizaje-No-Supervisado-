"""Constantes y contratos del pipeline.

Centraliza lo reproducible: semilla, tamaños, esquema de variables, rangos
contractuales, definición de los arquetipos de cliente y rutas. Cualquier módulo
que necesite estos valores los importa de aquí.

El dataset es de **segmentación de clientes** (no supervisado): no hay variable
objetivo. `cliente_id` es solo identificador y NO entra al espacio de features.
"""
from __future__ import annotations

from pathlib import Path

# ── Reproducibilidad ────────────────────────────────────────────────────────
RANDOM_STATE = 42
N_REGISTROS = 600          # ≥ 400 exigidos por el enunciado
PROP_OUTLIERS = 0.03       # ~3 % de clientes anómalos extremos (ruido para DBSCAN)

# ── Rangos de búsqueda de clustering ────────────────────────────────────────
K_RANGE = range(2, 13)     # método del codo y silhouette: k de 2 a 12

# k fijado tras el análisis (codo en 4, Silhouette empatado 4≈5, e interpretabilidad
# de negocio: el 5º cluster solo aísla outliers, no un segmento real). Coincide con
# los 4 arquetipos de diseño. Si se pone None, se elige por argmax de Silhouette.
K_FIJADO: int | None = 4

# ── Esquema del dataset ─────────────────────────────────────────────────────
ID_COL = "cliente_id"

# Las 9 variables de comportamiento (todas numéricas → todas se estandarizan).
FEATURES: list[str] = [
    "frecuencia_compras_mes",
    "ticket_promedio_usd",
    "dias_desde_ultima_compra",
    "num_categorias_distintas",
    "porcentaje_compras_con_descuento",
    "num_devoluciones_año",
    "horas_navegacion_semana",
    "num_reviews_escritos",
    "tasa_abandono_carrito",
]

# Rangos válidos del enunciado (contrato de generación y validación).
RANGOS: dict[str, tuple[float, float]] = {
    "frecuencia_compras_mes": (0.5, 20),
    "ticket_promedio_usd": (5, 500),
    "dias_desde_ultima_compra": (1, 365),
    "num_categorias_distintas": (1, 15),
    "porcentaje_compras_con_descuento": (0.0, 1.0),
    "num_devoluciones_año": (0, 10),
    "horas_navegacion_semana": (0.5, 30),
    "num_reviews_escritos": (0, 50),
    "tasa_abandono_carrito": (0.0, 1.0),
}

# Variables que deben quedar como enteros (las demás son continuas).
VARIABLES_ENTERAS = {
    "num_categorias_distintas",
    "num_devoluciones_año",
    "num_reviews_escritos",
}

# Decimales de redondeo de las variables continuas (las enteras no figuran).
DECIMALES = {
    "frecuencia_compras_mes": 1,
    "ticket_promedio_usd": 2,
    "dias_desde_ultima_compra": 0,
    "porcentaje_compras_con_descuento": 3,
    "horas_navegacion_semana": 1,
    "tasa_abandono_carrito": 3,
}

# ── Arquetipos de cliente ────────────────────────────────────────────────────
# Cada arquetipo define, por variable, la BANDA central (low, high) desde la que
# se muestrea el comportamiento típico; data_generation añade ruido gaussiano y
# clipa al rango contractual. Las bandas se solapan a propósito (no perfectamente
# separables): A y D comparten navegación/abandono altos y se separan por
# devoluciones; C queda aislado por la recencia; B es el opuesto de baja fricción.
# `proporcion` reparte los N registros (suma ≈ 1).
ARQUETIPOS: dict[str, dict] = {
    "A": {
        "nombre": "Investigador Recurrente",
        "alias": "research-heavy shopper",
        "accion": "Remarketing y recuperación de carrito abandonado.",
        "proporcion": 0.26,
        "bandas": {
            "frecuencia_compras_mes": (2, 6),
            "ticket_promedio_usd": (60, 180),
            "dias_desde_ultima_compra": (20, 90),
            "num_categorias_distintas": (9, 14),
            "porcentaje_compras_con_descuento": (0.40, 0.70),
            "num_devoluciones_año": (0, 2),
            "horas_navegacion_semana": (18, 28),
            "num_reviews_escritos": (10, 30),
            "tasa_abandono_carrito": (0.55, 0.85),
        },
    },
    "B": {
        "nombre": "Comprador Eficiente",
        "alias": "low-friction buyer",
        "accion": "Programa de fidelización / puntos.",
        "proporcion": 0.26,
        "bandas": {
            "frecuencia_compras_mes": (10, 18),
            "ticket_promedio_usd": (120, 300),
            "dias_desde_ultima_compra": (1, 20),
            "num_categorias_distintas": (4, 9),
            "porcentaje_compras_con_descuento": (0.10, 0.40),
            "num_devoluciones_año": (0, 2),
            "horas_navegacion_semana": (1, 6),
            "num_reviews_escritos": (3, 15),
            "tasa_abandono_carrito": (0.02, 0.20),
        },
    },
    "C": {
        "nombre": "Cliente en Fuga",
        "alias": "at-risk / churn",
        "accion": "Campaña de reactivación.",
        "proporcion": 0.22,
        "bandas": {
            "frecuencia_compras_mes": (0.5, 3),
            "ticket_promedio_usd": (20, 120),
            "dias_desde_ultima_compra": (150, 360),
            "num_categorias_distintas": (2, 6),
            "porcentaje_compras_con_descuento": (0.30, 0.60),
            "num_devoluciones_año": (0, 2),
            "horas_navegacion_semana": (0.5, 6),
            "num_reviews_escritos": (0, 5),
            "tasa_abandono_carrito": (0.40, 0.70),
        },
    },
    "D": {
        "nombre": "Comprador Disconforme",
        "alias": "devolvedor frecuente",
        "accion": "Mejorar fichas de producto y recomendaciones.",
        "proporcion": 0.26,
        "bandas": {
            "frecuencia_compras_mes": (5, 11),
            "ticket_promedio_usd": (100, 280),
            "dias_desde_ultima_compra": (10, 60),
            "num_categorias_distintas": (6, 12),
            "porcentaje_compras_con_descuento": (0.30, 0.60),
            "num_devoluciones_año": (6, 10),
            "horas_navegacion_semana": (10, 22),
            "num_reviews_escritos": (8, 25),
            "tasa_abandono_carrito": (0.40, 0.70),
        },
    },
}

# Fracción del ancho de banda usada como desviación del ruido gaussiano. Valores
# altos = arquetipos más difusos (más solapamiento, k menos obvio).
RUIDO_FRAC = 0.28

# ── Rutas ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figuras"
DATASET_CSV = DATA_DIR / "clientes.csv"
