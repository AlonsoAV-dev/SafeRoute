# Datos y artefactos locales

Esta carpeta contiene registros delictivos, la red vial, predicciones y modelos
entrenados. Su contenido está excluido de Git, salvo esta guía.

## Artefactos para iniciar el sistema actual

```text
Backend/data/
  red_vial_lima.graphml
  procesados_sidpol_v2/
    delitos_geolocalizados.csv
    entrenamiento_completo.json
    predicciones_tramos_random_forest.csv
    predicciones_tramos_xgboost.csv
    predicciones_tramos_lstm.csv
    metadata_modelo.json
    metadata_modelo_xgboost.json
    metadata_modelo_lstm.json
    metricas_random_forest.csv
    metricas_xgboost.csv
    metricas_lstm.csv
```

El marcador `entrenamiento_completo.json` selecciona la carpeta SIDPOL por
defecto. Cada modelo necesita sus predicciones exportadas para aparecer como
disponible. Los metadatos permiten identificar el periodo, la unidad de análisis
y la procedencia; las métricas alimentan la información del modelo.

Sin el marcador SIDPOL, la API utiliza la entrada anterior `DELITOS TOTAL.csv`
y la carpeta `procesados/`. También se pueden elegir los artefactos mediante
las variables de entorno `SAFEROUTE_DATASET_PATH` y `SAFEROUTE_MODEL_DIR`.

## Preparación y entrenamiento

La fuente configurada para SIDPOL es el Excel limpio ubicado en
`outputs/delitos-filtrados/DELITOS 2018-2026 FILTRADOS Y LIMPIOS.xlsx`.
Los pipelines generan CSV normalizados, matrices temporales, predicciones y
metadatos; los experimentos mantienen sus artefactos en `experimentos_sidpol/`.
Las instrucciones se encuentran en
[../README_ENTRENAMIENTO_SIDPOL.md](../README_ENTRENAMIENTO_SIDPOL.md) y
[../../tools/README.md](../../tools/README.md).

Para reproducir un experimento, se requieren sus entradas y artefactos con la
misma versión de red vial, orden de segmentos y periodos. Conservar los
manifiestos y el código congelado junto con los resultados.

Los archivos de datos y predicciones deben entregarse por un medio separado
del repositorio de código. Un clon de GitHub no incluye esos artefactos.
