"""Punto de entrada del Ejercicio 2 - Aprendizaje No Supervisado.

Orquesta el pipeline completo de punta a punta SIN Jupyter (reproducibilidad:
"corre de inicio a fin sin errores"). Genera el dataset por arquetipos, corre el
EDA, demuestra el efecto de la estandarización, elige k con codo + Silhouette,
entrena K-Means, proyecta con PCA, barre DBSCAN, caracteriza los segmentos y
guarda todas las figuras en docs/figuras/. La lógica vive en pipeline/; aquí solo
se orquesta y se persiste.
"""
from __future__ import annotations

import sys

# Consolas Windows (cp1252) no codifican '→'/tildes en stdout; forzar UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

import matplotlib

matplotlib.use("Agg")  # backend headless: guardar figuras sin mostrar ventana

import pandas as pd

from pipeline import (
    clustering,
    config,
    data_generation,
    dimensionality,
    eda,
    preprocessing,
    segmentation,
)

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def _guardar(fig, nombre: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ruta = config.FIGURES_DIR / nombre
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    print(f"  figura → {ruta.relative_to(config.ROOT)}")


def main() -> None:
    print("=" * 72)
    print("  Ejercicio 2 — Aprendizaje No Supervisado (segmentación de clientes)")
    print("=" * 72)

    # ── 1. Dataset ──────────────────────────────────────────────────────────
    print("\n[1] Generando dataset sintético por arquetipos…")
    df = data_generation.generar_dataset()
    data_generation.guardar_dataset(df)
    print(f"  {len(df)} clientes → {config.DATASET_CSV.relative_to(config.ROOT)}")
    print("  Reparto por arquetipo de diseño:")
    print(df["arquetipo_real"].value_counts().to_string())
    print("  Reglas de coherencia aplicadas:")
    for r in data_generation.REGLAS_COHERENCIA:
        print(f"    · {r}")

    # ── 2. EDA ──────────────────────────────────────────────────────────────
    print("\n[2] Análisis exploratorio…")
    print(eda.estadisticas_descriptivas(df).round(2).to_string())
    print("\n  Diagnóstico de escalas (justifica estandarizar):")
    print(eda.resumen_escalas(df).round(2).to_string())
    print("\n  Atípicos por variable (regla IQR, se reportan y se retienen):")
    print(eda.detectar_outliers_iqr(df).to_string())
    _guardar(eda.fig_pairplot(df), "01_pairplot.png")
    _guardar(eda.fig_heatmap_correlacion(df), "02_correlacion.png")
    _guardar(eda.fig_boxplots_escala(df), "03_escalas_boxplot.png")

    # ── 3. Preprocesamiento ─────────────────────────────────────────────────
    print("\n[3] Preprocesamiento (exclusión de cliente_id + StandardScaler)…")
    datos = preprocessing.preparar(df)
    print(f"  matriz de features: {datos.X.shape[0]}×{datos.X.shape[1]} "
          f"({', '.join(datos.feature_names)})")

    # ── 4. K-Means: codo + Silhouette + estandarización ─────────────────────
    print("\n[4] K-Means: método del codo y Silhouette…")
    inercia = clustering.inercia_por_k(datos.X_scaled)
    silhouette = clustering.silhouette_por_k(datos.X_scaled)
    k_auto = clustering.sugerir_k(silhouette)
    k = config.K_FIJADO if config.K_FIJADO is not None else k_auto
    print("  Inercia por k:")
    print(inercia.round(1).to_string())
    print("  Silhouette por k:")
    print(silhouette.round(4).to_string())
    print(f"  → Silhouette máximo en k={k_auto} ({silhouette[k_auto]:.4f}); "
          f"k adoptado = {k} (Silhouette={silhouette[k]:.4f}).")
    if config.K_FIJADO is not None and k_auto != k:
        print(f"    Se fija k={k}: el codo está en {k} y k={k_auto} solo aísla "
              f"outliers (Δ Silhouette={silhouette[k_auto]-silhouette[k]:+.4f}).")

    comparacion = clustering.comparar_estandarizacion(datos.X, datos.X_scaled, k)
    print("\n  Silhouette con vs sin estandarizar (k={}):".format(k))
    print(comparacion.round(4).to_string())
    _guardar(clustering.fig_codo(inercia), "04_codo.png")
    _guardar(clustering.fig_silhouette(silhouette, k), "05_silhouette.png")
    _guardar(clustering.fig_comparacion_estandarizacion(comparacion),
             "06_estandarizacion.png")

    # ── 5. K-Means final + centroides ───────────────────────────────────────
    print(f"\n[5] Entrenando K-Means final (k={k})…")
    km, labels_km = clustering.entrenar_kmeans(datos.X_scaled, k)
    df["cluster"] = labels_km
    centroides = clustering.centroides_escala_original(km, datos.scaler,
                                                       datos.feature_names)
    print("  Centroides (escala original):")
    print(centroides.round(2).to_string())

    # ── 6. PCA ──────────────────────────────────────────────────────────────
    print("\n[6] PCA a 2 componentes…")
    pca, coords = dimensionality.ajustar_pca(datos.X_scaled)
    var = dimensionality.varianza_explicada(pca)
    print(f"  Varianza explicada: {var.round(4).to_dict()} "
          f"(total 2D = {var.sum()*100:.1f}%)")
    _guardar(dimensionality.fig_pca_kmeans(coords, labels_km, pca), "07_pca_kmeans.png")

    # ── 7. DBSCAN ───────────────────────────────────────────────────────────
    print("\n[7] DBSCAN: barrido de eps/min_samples…")
    tabla_db = clustering.barrido_dbscan(datos.X_scaled)
    print(tabla_db.to_string(index=False))
    mejor = clustering.mejor_dbscan(tabla_db)
    eps, ms = float(mejor["eps"]), int(mejor["min_samples"])
    print(f"  → Mejor configuración: eps={eps}, min_samples={ms} "
          f"({int(mejor['n_clusters'])} clusters, {int(mejor['n_ruido'])} ruido)")
    _db, labels_db = clustering.entrenar_dbscan(datos.X_scaled, eps, ms)
    _guardar(dimensionality.fig_pca_dbscan(coords, labels_db, pca), "08_pca_dbscan.png")

    # ── 8. Caracterización de segmentos ─────────────────────────────────────
    print("\n[8] Caracterización de segmentos…")
    medias = segmentation.caracterizar(df, labels_km)
    resumen = segmentation.tabla_resumen(medias, labels_km)
    print(resumen.to_string())
    _guardar(segmentation.fig_heatmap_centroides(medias), "09_centroides_heatmap.png")

    # ── 9. Validación contra el diseño ──────────────────────────────────────
    print("\n[9] Validación: K-Means vs arquetipos de diseño…")
    contingencia, ari = segmentation.concordancia_con_arquetipos(df, labels_km)
    print(contingencia.to_string())
    print(f"  Rand ajustado (ARI) K-Means vs arquetipo_real = {ari:.4f}")

    print("\n✓ Pipeline completado sin errores.")


if __name__ == "__main__":
    main()
