# Modos de desplazamiento y tráfico

`POST /api/route/calculate` acepta `mode: "walk" | "drive"` (drive por defecto).
Los dos modos conservan el campo de riesgo, A* y el límite de desvío de 50 %.
Walk mantiene el peso delictivo y las restricciones de zonas rojas/naranjas
evitables. Drive usa temporalmente peso delictivo cero, sin excluir zonas por
su color. La interfaz envía `beta: 10` al caminar y `beta: 0` en vehículo,
conservando el tráfico como criterio independiente del riesgo. Las alertas
preventivas y una capa específica para robo de vehículos todavía no están
integradas. Los modelos y sus artefactos de entrenamiento no se modifican.

## Archivos y flujo

- `app/services/routing.py`: carga del grafo, riesgo, búsqueda y métricas.
- `app/services/road_networks.py`: red OSM `network_type="walk"`, independiente
  del grafo drive, con corredores persistidos en `data/road_networks/`.
- `app/services/routing_config.py`: pesos, normalización y configuración ambiental.
- `app/services/google_traffic.py`: solicitud y decodificación de intervalos.
- `app/services/traffic_matching.py`: asociación espacial en UTM 18S, Lima.

Solicitud → red walk/drive → RiskScore → tráfico drive → costos → A* → respuesta.
Google nunca devuelve la geometría final del sistema. Sus tiempos tampoco
se presentan como el tiempo de nuestra ruta OSM.

## Configuración y uso

Copiar `.env.example` a `.env` en Backend y reiniciar la API. El backend carga
ese archivo; las variables ya exportadas en la terminal tienen prioridad.
La clave vive únicamente en `GOOGLE_MAPS_API_KEY` del servidor.

```json
{"origin": [-12.0464, -77.0428], "destination": [-12.0514, -77.0349],
 "mode": "walk", "modelo_riesgo": "random_forest", "routePreference": "safe"}
```

Para drive, cambiar mode. La respuesta mantiene `safe_route` y
`traditional_route`, y agrega `mode`, `route`, `distance_m`, `duration_s`,
`risk_score` y `traffic` para la preferencia solicitada. Cada alternativa
también incluye esas métricas y la cobertura de tráfico por segmento.
`risk_used_for_routing` indica si el riesgo interviene en la selección. El
score delictivo no se pone artificialmente a cero: sigue siendo informativo
en drive. Los nombres `safe_route` y `routePreference: "safe"` se conservan
por compatibilidad; la interfaz presenta ese resultado vehicular como
"Ruta por distancia y tráfico".

`traffic_layer` contiene los intervalos geográficos recibidos para dibujar
la congestión sin sustituir la geometría de las rutas de A*. En Vehículo,
la capa muestra líneas rojas para `TRAFFIC_JAM` y naranjas para `SLOW`;
`NORMAL` no se resalta. Cada línea conserva los límites del intervalo del
proveedor, sin pintar una calle completa por una observación parcial.
Se informa la hora de consulta en Lima y se puede ocultar la capa desde los
filtros del mapa. La leyenda diferencia tráfico y riesgo delictivo. Los datos
corresponden al corredor de la última ruta calculada, no a toda la vista del
mapa. Sin trazo no significa tráfico libre. Walk y los fallos del proveedor
devuelven una capa vacía. No se hacen solicitudes adicionales al proveedor
para dibujar esta capa.

En walk no se crea ni se consulta el cliente Google. Si los extractos de
`data/road_networks/` cubren el corredor, se construye la red con esos archivos
y se reutiliza su índice entre consultas que comparten los mismos extractos.
Para los demás corredores, se hace una solicitud acotada a Overpass. Si falla,
se obtienen extractos pequeños de la API de OSM. Se unen nodos y vías por ID
antes de simplificar para conservar las conexiones entre extractos. Las redes
descargadas se guardan como GraphML y los extractos conservan solo vías walk y
sus nodos, comprimidos.
El GraphML persistido permite repetir el corredor sin consultar Internet.
Para una cobertura amplia sin conexión, preparar un GraphML OSM de tipo walk
y definir `WALK_GRAPH_PATH`. No se usa un drive bidireccional como sustituto.

Si Overpass no responde, se puede preparar un extracto XML de OpenStreetMap:

```powershell
.\.venv\Scripts\python.exe tools\preparar_red_peatonal_xml.py extracto.osm Backend\data\road_networks\walk.graphml
```

La herramienta aplica el filtro walk de la versión instalada de OSMnx, incluye
caminos peatonales y excluye autopistas/accesos no aptos. El archivo local
`data/road_networks/walk_centro_lima.graphml` preparado durante la validación
cubre aproximadamente latitudes -12.06 a -12.04 y longitudes -77.05 a -77.03
(Lima Centro). No es una red peatonal de toda Lima. Solo se utiliza cuando
ambos puntos están dentro de su cobertura; otras áreas requieren un GraphML
más amplio o una descarga automática. La distancia máxima para ajustar un
punto a la red peatonal es 250 m. `OSM_REQUEST_TIMEOUT_SECONDS` limita cada HTTP
con un máximo adicional de 20 s. `WALK_DOWNLOAD_BUDGET_SECONDS=120` limita el
presupuesto disponible al iniciar cada solicitud; no se hacen reintentos
indefinidos de Overpass. El respaldo admite hasta 16 extractos de 0.02° por
lado, solicitados secuencialmente; áreas mayores necesitan Overpass o un grafo
preparado. No se persisten respuestas incompletas ni GraphML a medio escribir.
El ajuste peatonal elige nodos cercanos de una componente común: un pequeño
sendero aislado en una plaza no impide usar la red conectada próxima. No se
inventan aristas entre componentes; los accesos al grafo se muestran punteados.

El respaldo usa el [endpoint oficial de extractos pequeños de OSM](https://wiki.openstreetmap.org/wiki/API_v0.6#Retrieving_map_data_by_bounding_box:_GET_/api/0.6/map).
La validación del recorrido por Javier Prado generó un corredor local con
22 849 nodos y 64 022 aristas; se comprobó su recarga sin acceso HTTP. Esta
cobertura tampoco representa toda Lima.

## Costo

Para cada arista se integra:

`distance_norm × (alpha + beta × risk + gamma × traffic + delta × risk × traffic)`.

`risk` y `traffic` están en [0,1]. La escala de distancia es común al grafo:
el máximo de `DISTANCE_NORMALIZATION_M` y su longitud de arista máxima.
Esto mantiene distance_norm en [0,1] y la suma independiente de cómo se
fragmente una calle. Walk omite los dos términos de tráfico. Delta inicia en
cero. En walk, beta procede de `BETA_RISK=10`; en drive, de
`DRIVE_BETA_RISK=0`, salvo un beta explícito en la solicitud.
La ruta tradicional sigue siendo la de menor distancia; la recomendada se
elige por el costo configurado entre alternativas admisibles de A*.
La exploración de alternativas es acotada, no una enumeración exhaustiva.

Con drive beta=0 y delta=0, el costo es únicamente
`distance_norm × (alpha + gamma × traffic)`. Se omiten las exclusiones de
rojo/naranja, los barridos de beta y las búsquedas guiadas por exposición
delictiva. Se compara A* por ese costo con la ruta más corta, respetando el
límite de desvío de 50 %. Si el óptimo combinado supera ese límite, se usa la
referencia por distancia; no se garantiza un óptimo con restricción de
distancia mediante esta búsqueda acotada. Sin observaciones de tráfico, el
fallback cero hace que el criterio quede en distancia.

El heatmap y el riesgo medido no cambian al apagar su peso. Para restaurar
riesgo en drive se puede cambiar `DRIVE_BETA_RISK` y reiniciar. Las llamadas
experimentales sin mode conservan su política y beta históricos.

## Cobertura y tiempo

La primera versión hace una consulta Google por OD con DRIVE, TRAFFIC_AWARE,
TRAFFIC_ON_POLYLINE y HIGH_QUALITY. No pide alternativas ni hace consultas por
arista. La asociación muestrea cada geometría OSM dirigida y exige distancia,
orientación y cobertura mínima configurables. No se propaga un intervalo a
todo el grafo. Calles paralelas muy próximas y pasos a distinto nivel siguen
siendo ambiguos sin identificadores comunes o información de elevación.

Una arista sin datos conserva traffic_known=false; su score por defecto es
cero, configurable. Esto significa desconocido, no una observación de tráfico
libre. La cobertura del recorrido se informa separadamente. Ante clave
ausente, respuesta vacía, intervalos ausentes, timeout, HTTP o cuota, A* sigue
funcionando con ese fallback. Un fallo en la asociación espacial también
restablece todas las aristas al fallback, con estado `matching_failed`.

Los tiempos son estimaciones locales: velocidad peatonal/vehicular configurable
y multiplicadores por categoría de congestión, no velocidades medidas ni
ETA de Google para nuestra ruta. El riesgo de caminos peatonales procede del
campo vial existente; no es una validación de un modelo peatonal específico.
Cuando el camino no tiene un identificador predicho, se consulta la predicción
espacial más cercana (hasta el límite de 1 km del modelo). Se etiqueta como
`spatial_transfer`. Si tampoco existe, se usa `WALK_UNKNOWN_RISK_SCORE=1`,
etiquetado `unavailable`; no se representa la falta de datos como riesgo cero.
El tráfico solicitado es actual; no reconstruye tráfico histórico de la fecha
de predicción del modelo delictivo.

La caché opcional del proveedor es en memoria, acotada, con clave OD redondeado
a cuatro decimales más hora UTC y TTL configurable. No almacena respuestas en
disco. Fallos no se conservan como observaciones válidas. Con Google activado
se omite la caché de rutas para no prolongar la vigencia de sus datos.

## Límites de Google

Routes API requiere facturación habilitada y acceso del proyecto. Una clave
gratuita de otro servicio Google no implica acceso a Routes ni tráfico gratis.
Las polylines con tráfico tienen facturación superior:
https://developers.google.com/maps/documentation/routes/traffic_on_polylines

Las condiciones estándar, sección 19.2, prohíben combinar contenido de Routes
con un mapa ajeno a Google. La excepción de caché 19.3 es para latitud/longitud,
no una autorización general para almacenar observaciones de tráfico:
https://cloud.google.com/maps-platform/terms/maps-service-terms

Por eso GOOGLE_TRAFFIC_ENABLED=false y TTL=0 son la configuración de la
plantilla `.env.example`. La instalación local se activó expresamente para
pruebas en la app con GOOGLE_TRAFFIC_ENABLED=true y TTL=0. No se modifican las
condiciones aplicables ni se habilita la caché de tráfico por esta activación.

## Estado local y evaluación de proveedores

La instalación local conserva Leaflet/OpenStreetMap y usa tráfico de Google
en modo drive por solicitud expresa del usuario para probarlo en la app.
A* calcula las rutas y Google aporta solamente las observaciones de tráfico
para los segmentos que satisfacen la asociación espacial. Walk no consulta
al proveedor. Tanto la caché del proveedor como la caché de rutas drive
están desactivadas mientras Google está habilitado.

La primera consulta aislada real del 15-10-2026 entre dos puntos públicos de
Lima Centro devolvió 78 pequeños segmentos de la polyline de Google (53
NORMAL, 23 SLOW y 2 TRAFFIC_JAM). Estos conteos no son aristas OSM ni
porcentajes de distancia, y cambian con el momento de la consulta. Esa
prueba confirma acceso a esa solicitud, sin verificar cuotas restantes ni
costos efectivos.

La primera candidata es **HERE Traffic API v7**, pendiente de una cuenta con
acceso a Traffic, comprobación de cobertura efectiva en Lima y condiciones
del plan. No se ha integrado ni se promete acceso gratuito.

| Criterio | HERE Traffic v7 | TomTom Traffic |
| --- | --- | --- |
| Tráfico para varias calles | Consulta por bbox/corredor con geometrías `shape` | Vector Flow Tiles contiene geometrías de calles; Flow Segment Data devuelve el tramo próximo a un punto |
| Encaje inicial | Una consulta del corredor y asociación con OSM | Decodificar teselas vectoriales; evitar una consulta por cada arista |
| Uso combinado | Sección 6.4(a) permite resultados derivados con datos de terceros, sujetos a licencia y atribución | Pendiente de verificar condiciones específicas del servicio/plan para este uso |
| Disponibilidad | Validar datos de Traffic v7 y cobertura por calle con una cuenta; HERE publica Perú en su cobertura de teselas de tráfico | La tabla Traffic API publica cobertura de flujo e incidentes para Perú |

Propuesta para HERE: obtener bbox de la red vehicular admisible, solicitar
`/v7/flow` con `locationReferencing=shape`, convertir `jamFactor / 10` a
score [0,1] y conservar geometría, dirección, fecha y confianza por segmento.
El `jamFactor` está documentado entre 0 y 10; 10 representa cierre y requiere
una regla de transitabilidad, no tratarlo simplemente como congestión.
Filtrar observaciones por confianza para distinguir datos actuales de
estimaciones históricas. Reutilizar la asociación espacial y los costos de
A*, añadiendo un adaptador separado y metadatos del proveedor.

No modificar ni publicar el grafo OSM con datos propietarios incorporados.
La atribución debe distinguir OSM, HERE y RiskScore. Revisar las condiciones
específicas antes de activar una caché: 6.4(j) limita almacenamiento y 6.4(l)
restringe usar una solicitud para varios usuarios. La caché actual de Google
no se habilita ni se traslada automáticamente a HERE.

Fuentes oficiales consultadas el 15-10-2026:

- [HERE: consulta de flujo por área/corredor](https://docs.here.com/traffic-api/docs/how-to-request-flow-data)
- [HERE: geometrías shape y acceso](https://docs.here.com/traffic-api/docs/send-request-readme)
- [HERE: jamFactor, transitabilidad y confianza](https://docs.here.com/traffic-api/docs/flow)
- [HERE: condiciones, secciones 6.4(a), (b), (j), (l)](https://legal.here.com/us-en/terms/here-platform-terms)
- [HERE: cobertura de teselas de tráfico](https://docs.here.com/traffic-api/docs/traffic-vector-tile-traffic)
- [HERE: planes](https://www.here.com/get-started/pricing)
- [TomTom: geometrías y tráfico en teselas vectoriales](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/vector-flow-tiles)
- [TomTom: Flow Segment Data](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/flow-segment-data)
- [TomTom: cobertura por país](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/product-information/market-coverage)

## Validación

Desde la raíz:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s Backend\tests -t Backend -v
```

Las pruebas nuevas cubren costos, interacción, tráfico normalizado,
orientación/cobertura, errores del proveedor, TTL y aislamiento de walk.
Los experimentos que llaman a generate_route_comparison sin mode mantienen
su política histórica; el API siempre envía un modo explícito.

Validación realizada: 69 pruebas unitarias correctas, lint y compilación del
frontend correctos, 11 aserciones Postman antes de activar Google sobre tres solicitudes locales
(drive 200, walk 200, modo inválido 422), y cálculo peatonal verificado desde
la interfaz. Postman se ejecutó con `--no-report-events`.

Tras activar Google en la instalación local también se verificó drive con
HTTP 200, `traffic.enabled=true`, observaciones asociadas a aristas OSM y
el término TrafficScore en el costo de A*. La interfaz mostró proveedor y
cobertura en el detalle del recorrido. Walk mantuvo HTTP 200 y
`traffic.enabled=false`. La cobertura es parcial y depende del corredor;
no representa observaciones para todas las calles de la ruta recomendada.
