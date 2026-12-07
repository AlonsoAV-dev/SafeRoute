# SafeRoute

SafeRoute es un sistema web para explorar el riesgo delictivo estimado y
comparar recorridos a pie y en vehículo en Lima Metropolitana. El sistema
combina redes de OpenStreetMap con predicciones de riesgo por segmento vial.

## Capturas de la aplicación

### Recorrido a pie

La ruta peatonal recomendada se visualiza junto con una alternativa y el campo
de riesgo del mapa.

![Mapa de la aplicación con una ruta recomendada a pie](docs/screenshots/ruta-peatonal.jpg)

### Tráfico vehicular

La vista vehicular diferencia los tramos de tráfico lento y congestión alta, y
presenta las observaciones disponibles junto con la ruta.

![Mapa de la aplicación con tráfico vehicular observado](docs/screenshots/trafico-vehicular.jpg)

### Desvío vehicular

La comparación muestra una ruta recomendada y la ruta de referencia para un
recorrido en automóvil.

![Mapa de la aplicación con un desvío vehicular recomendado](docs/screenshots/desvio-vehicular.jpg)

La aplicación ofrece Random Forest, XGBoost y LSTM cuando sus predicciones
están disponibles. El mapa y el ruteo emplean el mismo campo espacial de riesgo.

## Estructura del proyecto

```text
Backend/
  app/main.py                       API FastAPI
  app/services/                     Predicciones, campo de riesgo y rutas A*
  app/flujo_entrenamiento/           Pipeline de entrenamiento inicial
  app/flujo_entrenamiento_sidpol/    Procesamiento y experimentos SIDPOL
  config_*.json                     Configuraciones de los experimentos
  data/README.md                    Instrucciones para los artefactos locales
  tests/                            Pruebas del backend
Frontend/SafeRoute-app/
  src/components/                   Formulario, mapa y comparación de rutas
  src/lib/                          Presentación y representación del riesgo
tools/                              Preparación, evaluación y exportación
```

Los registros, la red vial, los modelos y los resultados se conservan localmente
y están excluidos de Git. Un clon del código necesita los artefactos descritos en
[Backend/data/README.md](Backend/data/README.md) para iniciar la API con las
predicciones del proyecto.

## Requisitos

- Python 3.11 o superior.
- Node.js 20.19 o superior dentro de la rama 20, o Node.js 22.12 o superior,
  de acuerdo con la versión de Vite instalada.
- npm y acceso a internet para instalar dependencias, consultar direcciones y
  descargar las teselas de OpenStreetMap.

## Iniciar el backend

El ruteo admite **peatón y vehículo**. La configuración de redes, costos y el
adaptador opcional de tráfico está en
[Backend/README_MOVILIDAD.md](Backend/README_MOVILIDAD.md).

Desde la raíz del proyecto, en una terminal de PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir Backend
```

La documentación de la API está en `http://127.0.0.1:8000/docs` y su estado en
`http://127.0.0.1:8000/health`. La primera carga procesa los registros y carga
la red vial en memoria.

## Iniciar el frontend

En otra terminal, desde la raíz del proyecto:

```powershell
cd Frontend\SafeRoute-app
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Abrir `http://127.0.0.1:5173/`. Para consultar otra API, copiar `.env.example`
como `.env.local` y ajustar `VITE_API_URL`; reiniciar Vite después del cambio.
La aplicación utiliza la API local del puerto 8000. Las claves del proveedor
se configuran solo en `Backend/.env`, que Git excluye.

## Riesgo y generación de rutas

El índice exportado se obtiene como `0.5 * P(medio) + P(alto)`. El mapa y el
ruteo mensual utilizan el mismo campo espacial de riesgo. La ruta de referencia
minimiza la distancia. Al caminar, A* combina distancia y riesgo estimado para
recomendar un recorrido con menor exposición. En vehículo, combina distancia y
tráfico observado cuando hay datos disponibles. El riesgo delictivo se informa
por separado. La congestión no se utiliza como medida de riesgo delictivo.

Las redes de peatones y vehículos se procesan por separado. La red peatonal de
OpenStreetMap incluye las veredas y pasos peatonales disponibles en los datos.
El origen y el destino se ajustan a nodos conectados de la red elegida antes
de calcular las rutas con A*. Los tiempos utilizan las velocidades configuradas
en el proyecto de 4,8 km/h a pie y 25 km/h en vehículo. Los intervalos de
tráfico observados ajustan la estimación vehicular.

La ruta elegida se dibuja con puntos azules a pie y una línea azul en vehículo.
Las alternativas se muestran en gris. En vehículo, el mapa marca los tramos de
tráfico lento en naranja y la congestión alta en rojo cuando hay observaciones.
El costo por tramo integra la distancia normalizada, el riesgo y, en vehículo,
los términos de tráfico configurados. A pie no aplica el costo de tráfico. Los
parámetros se encuentran en `Backend/.env.example` y en
`Frontend/SafeRoute-app/src/App.jsx`.

Endpoints principales:

- `GET /health` y `GET /api/models`.
- `GET /api/crime-filters`, `/api/crime-points` y `/api/heatmap`.
- `GET /api/risk-surface` y `/api/risk-segments`.
- `POST /api/route/calculate`.
- `GET /api/stats`.

## Entrenamiento y experimentación

La configuración SIDPOL y sus comandos están en
[Backend/README_ENTRENAMIENTO_SIDPOL.md](Backend/README_ENTRENAMIENTO_SIDPOL.md).
Los scripts mensuales, LSTM y de evaluación se describen en
[tools/README.md](tools/README.md). Para ejecutarlos, instalar también:

```powershell
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements-experimentos.txt
```

Cada experimento conserva su propio periodo, etiquetas y configuración. Los
resultados de buffer, snapping y NKDE deben consultarse con su procedencia.
Las copias de código congelado y sus registros forman parte de los artefactos
locales de investigación.

## Pruebas existentes

Estos comandos permiten ejecutar las pruebas y verificaciones disponibles:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s Backend\tests -t Backend -v
cd Frontend\SafeRoute-app
npm run lint
npm run build
```

## Archivos excluidos de Git

El `.gitignore` excluye entornos virtuales, `node_modules`, compilaciones,
cachés, variables de entorno locales, libros Excel, artefactos de modelos,
`Backend/data`, `outputs`, `tmp` y documentos locales de la tesis. Se conservan
el código, las pruebas, esta guía, los ejemplos de configuración y la captura
de la interfaz.
