# Aprendizaje No Supervisado — Segmentación de clientes

Ejercicio de *clustering* sin variable objetivo: a partir de un conjunto de datos
sintético y coherente de comportamiento de clientes (600 registros, 9 variables),
se descubren segmentos con K-Means y DBSCAN, se reduce la dimensionalidad con PCA
para visualizarlos y se caracteriza cada segmento con una acción de negocio.

## Contenido

- **Dataset sintético** (600 clientes) generado por **arquetipos** de
  comportamiento con reglas de coherencia y solapamiento intencional
  (`pipeline/data_generation.py`).
- **EDA**: estadísticas descriptivas, correlaciones, diagnóstico de escalas
  (justifica estandarizar) y detección de atípicos por IQR.
- **Preprocesamiento**: exclusión del identificador y `StandardScaler` sobre las
  9 variables de comportamiento.
- **K-Means**: elección de *k* con método del codo + Silhouette, comparación con
  vs. sin estandarización, entrenamiento final y centroides en escala original.
- **PCA** a 2 componentes para proyectar y visualizar los clusters.
- **DBSCAN**: barrido de `eps`/`min_samples` como clustering alternativo basado
  en densidad (detecta ruido).
- **Caracterización y validación**: perfilado de cada segmento y concordancia con
  los arquetipos de diseño mediante el índice de Rand ajustado (ARI).

## Estructura

```
.
├── main.py                  # Orquesta el pipeline completo de punta a punta
├── pipeline/                # Lógica del pipeline
│   ├── config.py            # Constantes reproducibles (semilla, esquema, arquetipos)
│   ├── data_generation.py   # Generación del dataset por arquetipos
│   ├── preprocessing.py     # Exclusión de id + estandarización
│   ├── eda.py               # Análisis exploratorio y figuras
│   ├── clustering.py        # K-Means, codo/Silhouette y DBSCAN
│   ├── dimensionality.py    # Reducción dimensional con PCA
│   └── segmentation.py      # Caracterización y validación de segmentos
├── notebooks/
│   └── informe_no_supervisado.ipynb   # Análisis ejecutable en Jupyter
├── docs/figuras/            # Salida de figuras (generadas por main.py; no versionadas)
└── requirements.txt
```

## Instalación

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Uso

Ejecutar el pipeline completo (genera el dataset, corre el EDA, elige *k*, entrena
K-Means y DBSCAN, proyecta con PCA, caracteriza los segmentos y guarda las figuras
en `docs/figuras/`):

```bash
python main.py
```

También se puede recorrer paso a paso en el notebook
`notebooks/informe_no_supervisado.ipynb`.

## Reproducibilidad

Toda la aleatoriedad está fijada con `RANDOM_STATE = 42` (`pipeline/config.py`) y
las versiones de las dependencias están ancladas en `requirements.txt`. Los
artefactos derivados —el dataset y las figuras— no se versionan: se regeneran de
forma determinista al ejecutar `python main.py`, produciendo siempre los mismos
resultados (métricas y figuras idénticas).
