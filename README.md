# petmatch: encuentra a tu perro perdido por su foto

[![CI](https://github.com/enriquegiottonini/mcd-petmatch/actions/workflows/ci.yml/badge.svg)](https://github.com/enriquegiottonini/mcd-petmatch/actions/workflows/ci.yml)

petmatch compara la foto de un perro con cientos de fotos y te muestra los perros más parecidos.
No busca la raza: busca **al mismo perro**.
Con fotos de adopción que nunca vio, pone al perro correcto primero 83 de cada 100 veces.

- **Autor:** [@enriquegiottonini](https://github.com/enriquegiottonini)
- **Repositorio:** <https://github.com/enriquegiottonini/mcd-petmatch>
- **Artículo en Medium:** pendiente.

## Contenido

1. [Problemática](#1-problemática)
2. [Términos que usa este documento](#2-términos-que-usa-este-documento)
3. [Metodología](#3-metodología)
4. [Reproducibilidad](#4-reproducibilidad)
5. [Resultados](#5-resultados)
6. [Demo](#6-demo)
7. [Estructura del proyecto](#7-estructura-del-proyecto)
8. [API](#8-api)
9. [Limitaciones y uso responsable](#9-limitaciones-y-uso-responsable)
10. [Licencias y atribución](#10-licencias-y-atribución)
11. [Referencias](#11-referencias)

## 1. Problemática

En México, muchos perros son de raza mezclada.
Buscar "un perro café mediano" no sirve para encontrar a un perro perdido.
Hay que reconocer **al individuo**: sus manchas, su cara, la forma de sus orejas.

Nuestra hipótesis es esta: si reunimos poco a poco fotos de perros en la calle, junto con fotos de otras
fuentes, podemos ayudar a quien busca a un perro perdido.
Un modelo compararía la foto del perro perdido con esas fotos y señalaría los perros más parecidos.

Este proyecto construye la parte técnica de esa idea: un modelo que reconoce perros individuales y una app
para usarlo.
Todavía no tiene fotos de perros de la calle de México.
Por ahora usa dos conjuntos públicos de fotos de perros (sección 3.1).

## 2. Términos que usa este documento

| Término | Qué significa aquí |
|---|---|
| Vector (o *embedding*) | La lista de 768 números con la que el modelo describe una foto. Fotos del mismo perro dan vectores parecidos. |
| Similitud | Qué tan parecidos son dos vectores, de −1 a 1. Es la multiplicación casilla por casilla de los dos vectores, sumada. |
| Galería | Las fotos guardadas contra las que se busca. La app trae 1,329 fotos de 279 perros. |
| Recall@1 | De cada 100 búsquedas, cuántas ponen al perro correcto en el primer lugar. Recall@5 cuenta los primeros 5 lugares. |
| mAP | Promedio de qué tan arriba quedan **todas** las fotos correctas, no solo la primera. Va de 0 a 1. |
| Conjunto de prueba | Perros que el modelo nunca usó al entrenar. Solo sirven para medir. |
| Recorte de cabeza | Una copia de la foto que solo deja la cabeza del perro, con un margen. |
| ArcFace | Una forma de entrenar que junta las fotos del mismo perro y separa las de perros distintos. |
| DVC | Herramienta que versiona los datos y ejecuta el pipeline paso a paso. |
| MLflow | Herramienta que registra cada entrenamiento y guarda los modelos aprobados. |
| CI | Integración continua: GitHub revisa y prueba el código en cada `push`. |
| Contenedor | Un paquete (Docker) con el programa y todo lo que necesita para correr. |

## 3. Metodología

El proyecto sigue estos pasos, en orden:

1. Obtener y validar dos conjuntos de fotos de perros.
2. Dividir los perros en entrenamiento, validación y prueba.
3. Recortar la cabeza de los perros en las fotos de PetFinder.
4. Ajustar un modelo de visión para que reconozca perros individuales.
5. Evaluarlo con perros que nunca vio, con fotos limpias y degradadas.
6. Aprobarlo con una puerta de calidad, registrarlo y publicarlo.
7. Servirlo en una app y una API, y vigilar su comportamiento.

DVC ejecuta los pasos 1 a 5 a partir de `dvc.yaml` y `params.yaml`.
Todos los parámetros están en `params.yaml`.

### 3.1 Datos

El proyecto usa dos conjuntos de fotos de perros.
En los dos, cada perro tiene varias fotos, así que el modelo aprende a reconocer individuos.

| Conjunto | Qué contiene | Cómo se obtiene | Licencia |
|---|---|---|---|
| DogFaceNet [1], [2] | 8,363 fotos de 1,393 perros. Caras alineadas de 224 × 224 píxeles. Mediana de 5 fotos por perro. | El pipeline lo descarga de Zenodo y verifica su checksum MD5. | CC-BY 4.0 |
| PetFinder [3] | 21,045 fotos de 4,809 perros en adopción en Malasia. Fotos completas, de cuerpo entero y fondos variados. | A mano: descarga el zip de Kaggle (requiere cuenta) y ponlo en `data/raw/`. | Reglas de la competencia de Kaggle |

De PetFinder solo usamos anuncios con **un solo perro** y al menos 2 fotos.
Así evitamos que un anuncio con varios perros mezcle identidades.

#### Cómo se dividen los perros

Dividimos **por perro, no por foto**.
Así ningún perro de prueba aparece al entrenar, igual que un perro perdido que el sistema nunca vio.

| Conjunto | Entrenamiento | Validación (para elegir la mejor época) | Prueba |
|---|---|---|---|
| DogFaceNet | 1,003 perros, 6,138 fotos | 111 perros, 617 fotos | 279 perros, 1,608 fotos |
| PetFinder | 3,428 perros, 14,859 fotos | 381 perros, 1,650 fotos | 1,000 perros, 4,536 fotos |

Los 1,000 perros de prueba de PetFinder son los mismos en todos los experimentos.
Por eso los resultados se pueden comparar entre sí.

Un paso de validación revisa los datos antes de entrenar.
Comprueba que no haya fotos ilegibles, perros con menos de 2 fotos ni perros repetidos entre conjuntos.
El resultado está en `reports/validation.json`: todas las revisiones pasaron.

#### Recortes de cabeza

Las fotos de PetFinder muestran al perro pequeño, de lado o junto a personas.
Por eso recortamos la cabeza de cada foto con el detector Grounding DINO [4].
El detector encontró una cabeza en 21,035 de 21,045 fotos (99.95 %).
Si no encuentra nada, se usa la foto completa.

Las cajas de las cabezas están en `boxes/petfinder_head.json` (2.4 MB).
Con ese archivo, reproducir el proyecto no necesita volver a detectar.

### 3.2 Modelos

| Modelo | Para qué se usa | Licencia | Tamaño |
|---|---|---|---|
| DINOv2-small [5] (`facebook/dinov2-small`) | Base que convierte cada foto en un vector | Apache-2.0 | 22 M parámetros |
| Pérdida ArcFace [6] | Ajuste fino: junta las fotos del mismo perro | — | — |
| Grounding DINO tiny [4] (`IDEA-Research/grounding-dino-tiny`) | Recortar la cabeza del perro antes de comparar | Apache-2.0 | 172 M parámetros, 689 MB |
| **Modelo publicado** `facebook/dinov2-small@248ab312` | El que usa la app | — | `models/model.pt`, 14 MB |

#### Cómo convierte el modelo una foto en un vector

1. La app recorta la cabeza del perro con Grounding DINO.
2. DINOv2 divide el recorte en pequeños cuadros y produce 384 números por cuadro.
3. El modelo junta dos resúmenes: uno global de la foto y el promedio de todos los cuadros.
   Eso da 384 + 384 = 768 números.
4. El modelo ajusta el vector para que mida 1.
   Así, la similitud entre dos fotos es la suma de sus números multiplicados casilla por casilla.

El ajuste fino solo cambia los últimos 2 bloques de DINOv2 y su capa final.
El resto queda congelado.
Por eso el archivo del modelo pesa 14 MB: solo guarda las partes que cambian.

El identificador `@248ab312` son los primeros caracteres del hash SHA-256 del archivo del modelo.
La API rechaza una galería construida con otro modelo, para no mezclar versiones.

### 3.3 Entrenamiento: dónde, cómo y cuánto tardó

#### Dónde

| Tarea | Equipo | Software |
|---|---|---|
| Entrenamiento y evaluación | Mac con chip Apple M4, 24 GB de memoria, GPU por MPS | Python 3.12.12, PyTorch 2.15.0, transformers 5.24.1 |
| Detección de cabezas en PetFinder | Cluster Yuca de ACARUS (Universidad de Sonora), GPU AMD Instinct MI210 | PyTorch 2.14.1 con ROCm 7.2, transformers 5.24.1 |
| CI y construcción de la imagen | Máquinas Linux de GitHub Actions | Python 3.12, Docker |

#### Cómo

El entrenamiento usa la pérdida ArcFace sobre 4,431 perros (1,003 de DogFaceNet y 3,428 de PetFinder).
Las fotos de PetFinder entran recortadas a la cabeza.
El entrenamiento degrada al azar el 60 % de las fotos: poca luz, ruido, desenfoque, rotación o JPEG fuerte.
Así el modelo aprende a reconocer perros en fotos malas.

| Parámetro (`params.yaml`, sección `train`) | Valor |
|---|---|
| Bloques de DINOv2 que se ajustan | 2 |
| Épocas | 6 |
| Fotos por lote | 64 |
| Tasa de aprendizaje: bloques de DINOv2 / centros de ArcFace | 2 × 10⁻⁵ / 1 × 10⁻³ |
| ArcFace: escala / margen | 30 / 0.3 |
| Proporción de fotos degradadas | 0.6 |
| Semilla | 42 |

Al final de cada época, el entrenamiento mide el mAP en los perros de validación.
Guarda la época con mejor mAP: fue la 6, con 0.843 (el modelo sin ajustar daba 0.744).

#### Cuánto tardó

| Paso | Dónde | Tiempo |
|---|---|---|
| Detectar la cabeza en 21,045 fotos | Yuca, 8 tareas en paralelo (SLURM) | 7.5 a 15.6 min por tarea; aprox. 1 h 10 min en total |
| Entrenar el modelo publicado | Mac M4 | 36.5 min (40.6 min dentro de `dvc repro`) |
| Entrenar solo con DogFaceNet | Mac M4 | 8.9 min |
| Entrenar con PetFinder en fotos completas | Mac M4 | 33.1 min |
| Ejecutar todo el pipeline (`dvc repro`), sin la detección | Mac M4 | aprox. 1 h 20 min |
| CI completa (pruebas y construcción de la imagen) | GitHub Actions | 2 min 54 s a 3 min 51 s |

Los tiempos de entrenamiento vienen de MLflow (figura 1).
Los de Yuca vienen del historial de trabajos de SLURM.
En otro equipo los tiempos cambian.

![Lista de entrenamientos en MLflow con su duración](docs/img/06-mlflow-corridas.jpg)

*Figura 1. MLflow registra cada entrenamiento con su duración. El modelo publicado es la corrida de
40.6 min.*

![Curva de mAP de validación por época en MLflow](docs/img/07-mlflow-val-map.jpg)

*Figura 2. mAP de validación por época. La curva roja (solo DogFaceNet) se mide solo en DogFaceNet.
Las curvas amarilla y azul promedian DogFaceNet y PetFinder, que es más difícil. Por eso, su altura no
se compara con la roja.*

### 3.4 Evaluación

Cada foto de prueba busca entre todas las demás fotos de prueba de su conjunto.
Contamos si el perro correcto queda primero (Recall@1) y qué tan arriba quedan sus otras fotos (mAP).
Comparamos el modelo con dos referencias: un histograma de color, que no aprende nada, y DINOv2 sin ajustar.

También probamos fotos degradadas a propósito, como fotos tomadas de noche o enviadas por chat.
Una prueba extra degrada la foto original **antes** de recortarla, igual que pasaría en la app.

### 3.5 Ciclo de vida del modelo (MLOps)

| Etapa | Cómo la aplicamos | Dónde verlo |
|---|---|---|
| Definir el problema y la métrica | Reconocer individuos, no razas. Recall@1 y mAP en perros nunca vistos. | Secciones 1 y 5 |
| Obtener y versionar datos | DVC [7] descarga DogFaceNet y verifica su MD5. PetFinder se valida al extraerlo. `dvc.lock` guarda el hash de cada archivo. | `dvc.yaml`, `dvc.lock` |
| Validar datos | Revisa fotos ilegibles, perros con pocas fotos y perros repetidos entre conjuntos. | `reports/validation.json` |
| Preparar datos | División por perro. Detección de cabezas en Yuca y recorte a partir de las cajas. | `boxes/petfinder_head.json`, `reports/detect_head.json` |
| Entrenar y registrar experimentos | ArcFace sobre DINOv2. MLflow [8] guarda parámetros, métricas por época y el modelo. | Figuras 1 y 2 |
| Evaluar | Línea base sin aprendizaje, modelo sin ajustar, comparación entre variantes y fotos degradadas. | `reports/*.json`, sección 5 |
| Puerta de calidad | El modelo debe superar mínimos de Recall@1 y mAP y no empeorar frente al modelo sin ajustar. | `params.yaml` (sección `gate`), `src/petmatch/gate.py` |
| Registrar el modelo | MLflow guarda cada versión. Solo la que pasa la puerta recibe el alias `production`. | Figura 3 |
| Integración continua | GitHub Actions corre lint, pruebas, la puerta de calidad y la construcción de la imagen. | Figura 4 |
| Empaquetar y desplegar | `make release` publica el modelo en `models/`. La imagen de Docker lo sirve sin internet. | `Dockerfile`, `compose.yaml`, sección 4 |
| Monitorear | La API expone métricas para Prometheus. `make drift` compara el tráfico con la referencia. | Figuras 5 y 6 |
| Mantener y reentrenar | `/feedback` registra si el perro era el correcto. `make retrain` reentrena, evalúa y vuelve a registrar. | `src/petmatch/drift.py`, `Makefile` |

![Registro de modelos en MLflow con dos versiones](docs/img/08-mlflow-registro.jpg)

*Figura 3. Registro de modelos en MLflow. La versión 2 pasó la puerta de calidad (`gate: passed`) y tiene
el alias `production`. La etiqueta `digest` coincide con el identificador del modelo publicado.*

![Corrida de GitHub Actions con los trabajos test y docker en verde](docs/img/09-ci-github-actions.jpg)

*Figura 4. Una corrida de la CI en GitHub Actions. Las pruebas tardaron 15 s y la imagen,
3 min 28 s.*

![Prometheus muestra la API como objetivo activo](docs/img/10-prometheus-objetivo.jpg)

*Figura 5. Prometheus lee las métricas de la API cada 15 segundos. El estado UP indica que la API
responde.*

![Consultas de Prometheus con peticiones por ruta y latencia media](docs/img/11-prometheus-metricas.jpg)

*Figura 6. Métricas de la API en Prometheus: peticiones por ruta y código de respuesta. Abajo, la
latencia media de búsqueda en el contenedor (2.80 s).*

#### Monitoreo y reentrenamiento

- **Qué se mide:** peticiones, latencia, similitud del mejor resultado y fotos sin cabeza detectada.
- **Deriva:** `make drift` compara las similitudes recientes con las de referencia (PSI y KS).
  Si la distribución cambia mucho, recomienda reentrenar.
- **Retroalimentación:** `/feedback` guarda si el perro correcto apareció.
  Si el Recall@1 de esas respuestas baja de 0.70, también recomienda reentrenar.
- **Reentrenar:** `make retrain` vuelve a entrenar, evalúa, pasa la puerta de calidad y registra el modelo.

## 4. Reproducibilidad

Hay tres caminos, del más rápido al más completo.

**Necesitas:** [Docker](https://www.docker.com/) para el camino A.
Para los caminos B y C necesitas además [uv](https://docs.astral.sh/uv/), `make` y unos 7 GB libres.
`uv` instala Python 3.12 por ti.

### A. Usar la app con el modelo publicado (unos minutos)

El modelo, la galería y sus fotos ya están en `models/`. No necesitas datos ni entrenar.

1. Clona el repositorio:
   ```bash
   git clone https://github.com/enriquegiottonini/mcd-petmatch.git
   cd mcd-petmatch
   ```
2. Construye y arranca la API. La primera construcción tarda unos minutos (3.5 min en GitHub Actions):
   ```bash
   docker compose up --build api
   ```
3. Abre <http://localhost:8000> en tu navegador.

Para ver también el monitoreo, arranca Prometheus junto con la API y abre <http://localhost:9090>:

```bash
docker compose up --build api prometheus
```

La imagen pesa 4.3 GB y funciona sin internet, porque trae los dos modelos dentro.
En CPU, cada búsqueda tarda aprox. 3 s y cada comparación de dos fotos aprox. 6 s.

### B. Entrenar y evaluar todo de nuevo (aprox. 1 h 20 min en un Mac M4)

1. Instala las dependencias:
   ```bash
   make setup
   ```
2. Descarga `petfinder-adoption-prediction.zip` de
   [Kaggle](https://www.kaggle.com/competitions/petfinder-adoption-prediction).
   Antes debes aceptar las reglas de la competencia. Pon el zip en `data/raw/`.
3. Ejecuta el pipeline completo. DogFaceNet se descarga solo:
   ```bash
   make pipeline
   ```
4. Revisa que el modelo pase la puerta de calidad y publícalo en `models/`:
   ```bash
   make gate
   make release
   ```
5. Arranca la app con el modelo nuevo:
   ```bash
   make serve
   ```

Si falta el zip de PetFinder, `make pipeline` se detiene y te dice dónde descargarlo.
`make test` corre las pruebas: no necesita GPU ni descargar modelos.

Para ver los entrenamientos en MLflow, usa el puerto 5001.
En macOS, el puerto 5000 lo ocupa AirPlay.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

### C. Detectar de nuevo las cabezas de PetFinder

Solo lo necesitas si cambias el detector o su configuración (`params.yaml`, sección `crop`).

- **En tu equipo:** `make detect`. Toma aprox. 4.7 h a 0.8 s por foto en un Mac M4.
- **En el cluster Yuca:** son 8 tareas en paralelo y aprox. 1 h 10 min.
  1. Sube el código y las fotos: `bash scripts/yuca_upload.sh`.
  2. En el nodo de login, instala el entorno: `bash scripts/setup_cluster.sh`.
  3. Manda el trabajo:
     `sbatch --account=<tu-cuenta> --array=0-7%4 --export=ALL,N_CHUNKS=8 slurm/detect.slurm`.
  4. Baja los resultados a `data/interim/petfinder_boxes/head/`.
  5. Únelos: `uv run python -m petmatch.detect merge --target head`.

Notas sobre Yuca:

- Los nodos de cálculo no tienen internet, así que el paso 1 también sube los pesos del detector.
- Si una foto tarda más de 10 minutos, la tarea se detiene sola. Al volver a mandarla, sigue donde se quedó.
- Algunos nodos de Yuca se colgaban en la primera foto. Puedes excluirlos con `--exclude`.

## 5. Resultados

Todas las cifras son de perros de prueba: perros que ningún modelo vio al entrenar.
Las fotos son limpias, sin degradar. Cada celda muestra Recall@1 / mAP.

<!-- tabla-resultados: generada desde reports/; tests/test_readme.py la verifica -->
| Modelo | DogFaceNet | PetFinder, foto completa | PetFinder, cabeza recortada |
|---|---|---|---|
| Histograma de color (sin aprendizaje) | 0.490 / 0.270 | 0.456 / 0.248 | 0.374 / 0.195 |
| DINOv2-small sin ajustar | 0.941 / 0.813 | 0.752 / 0.545 | 0.737 / 0.537 |
| Ajustado solo con DogFaceNet | 0.981 / 0.906 | 0.782 / 0.593 | 0.786 / 0.605 |
| + PetFinder, fotos completas | 0.975 / 0.908 | 0.845 / 0.688 | 0.830 / 0.671 |
| **+ PetFinder, cabezas recortadas (publicado)** | **0.974 / 0.907** | **0.833 / 0.671** | **0.833 / 0.680** |

Fuentes: `reports/metrics_color_hist.json`, `reports/metrics_pretrained.json`,
`reports/metrics_dfn_only.json`, `reports/metrics_pf_full.json` y `reports/metrics.json`.

### Fotos degradadas

La tabla muestra el Recall@1 en PetFinder con cabezas recortadas (`reports/metrics.json`).

| Degradación | DINOv2 sin ajustar | Modelo publicado |
|---|---|---|
| Ninguna | 0.737 | 0.833 |
| Poca luz | 0.706 | 0.812 |
| Sobreexpuesta | 0.714 | 0.813 |
| Ruido | 0.650 | 0.776 |
| Desenfoque | 0.579 | 0.737 |
| Rotación | 0.717 | 0.823 |
| JPEG fuerte | 0.656 | 0.771 |

En esa tabla, la degradación se aplica **después** de recortar.
En la app, en cambio, el detector recibe la foto ya degradada.
La prueba de punta a punta (`petmatch.e2e`) degrada la foto original, la recorta y la busca.
Usa 294 fotos de 60 perros de prueba (`reports/e2e_robustness.json`).

| Degradación | Cadena completa | Degradada después del recorte | Cabeza encontrada |
|---|---|---|---|
| Ninguna | 0.946 | 0.949 | 100 % |
| Poca luz | 0.912 | 0.915 | 100 % |
| Sobreexpuesta | 0.946 | 0.946 | 100 % |
| Ruido | 0.908 | 0.901 | 99.7 % |
| Desenfoque | 0.905 | 0.901 | 99.7 % |
| Rotación | 0.935 | 0.935 | 100 % |
| JPEG fuerte | 0.901 | 0.884 | 99.3 % |

Estos números son más altos que los de la tabla principal porque la búsqueda es entre solo 60 perros.

## 6. Demo

Para correrla, sigue el camino A de la [sección 4](#4-reproducibilidad):

```bash
docker compose up --build api
```

Después abre <http://localhost:8000>.
Si ya instalaste el proyecto con `make setup`, también puedes usar `make serve`.

**Qué hace:** subes una foto de origen y una foto objetivo del mismo perro.
La app esconde la foto objetivo entre los 279 perros de la galería y busca con la foto de origen.
Te dice si la encontró, en qué lugar quedó y cuáles son los perros más parecidos.
Al final de la página muestra los recortes y los vectores que comparó el modelo.
Las fotos que subes no se guardan.

![Pantalla de inicio de la app con dos cuadros para subir fotos](docs/img/01-app-inicio.jpg)

*Figura 7. Pantalla de inicio: una foto de origen, una foto objetivo y cuántos resultados ver (top-k).*

![La app encontró la foto objetivo en el primer lugar entre 280 candidatos](docs/img/02-app-encontrado.jpg)

*Figura 8. La app encontró la foto objetivo (fondo azul) en el lugar 1 de 280. Las demás tarjetas son
los perros más parecidos de la galería.*

![Resultado cuando la foto objetivo es de otro perro](docs/img/03-app-no-encontrado.jpg)

*Figura 9. Con otro perro como objetivo, la app no lo encuentra en el top-4. Muestra que quedó en el
lugar 177 de 280.*

![Detalles técnicos: recortes de cabeza y vectores dibujados como mapas de color](docs/img/04-app-detalles-tecnicos.jpg)

*Figura 10. Detalles técnicos. Cada casilla de color es uno de los 768 números del vector. La tercera
columna multiplica los dos vectores: su suma es la similitud (0.60).*

## 7. Estructura del proyecto

```text
mcd-petmatch/
├── src/petmatch/            Código del paquete
│   ├── data.py              Descarga y revisa DogFaceNet
│   ├── petfinder.py         Prepara PetFinder a partir del zip de Kaggle
│   ├── splits.py            Divide los perros en entrenamiento, validación y prueba
│   ├── validate.py          Valida los datos antes de entrenar
│   ├── detect.py            Detecta cabezas por partes (apto para SLURM)
│   ├── crop.py              Recorta las fotos a partir de las cajas
│   ├── datasets.py          Junta las fotos de entrenamiento y validación
│   ├── model.py             Red que convierte una foto en un vector
│   ├── train.py             Entrenamiento con ArcFace
│   ├── embed.py             Foto → vector, con el modelo elegido
│   ├── evalsets.py          Conjuntos de prueba
│   ├── evaluate.py          Evaluación con fotos limpias y degradadas
│   ├── e2e.py               Prueba de punta a punta con el detector
│   ├── metrics.py           Recall@k y mAP
│   ├── baselines.py         Línea base: histograma de color
│   ├── perturb.py           Degradaciones: poca luz, ruido, desenfoque, etc.
│   ├── index.py             Galería y búsqueda por similitud
│   ├── gate.py              Puerta de calidad
│   ├── register.py          Registro en MLflow
│   ├── release.py           Publica el modelo en models/
│   ├── cropper.py           Recorte de cabeza dentro de la API
│   ├── serve.py             API (FastAPI) y métricas para Prometheus
│   ├── drift.py             Detección de deriva
│   ├── static/index.html    La app web
│   └── config.py, artifacts.py
├── tests/                   Pruebas (pytest)
├── models/                  Modelo publicado, galería, fotos y procedencia
├── boxes/                   Cajas de las cabezas de PetFinder
├── reports/                 Métricas y reportes de cada paso
├── docs/img/                Capturas de este documento
├── scripts/                 Demo, comparación de modelos y scripts de Yuca
├── slurm/                   Trabajos para el cluster Yuca
├── monitoring/              Configuración de Prometheus
├── params.yaml              Todos los parámetros
├── dvc.yaml, dvc.lock       Pasos del pipeline y sus hashes
├── Dockerfile, compose.yaml Contenedores
├── Makefile                 Comandos cortos (make setup, make pipeline, …)
├── pyproject.toml, uv.lock  Dependencias
└── .github/workflows/ci.yml Integración continua
```

Comandos de `make`:

| Comando | Qué hace |
|---|---|
| `make setup` | Instala Python 3.12 y las dependencias |
| `make test` / `make lint` | Corre las pruebas / revisa el estilo del código |
| `make pipeline` | Ejecuta todo el pipeline con DVC |
| `make detect` | Detecta cabezas en PetFinder (lento) |
| `make gate` | Revisa la puerta de calidad |
| `make release` / `make register` | Publica el modelo en `models/` / lo registra en MLflow |
| `make serve` | Arranca la API en <http://localhost:8000> |
| `make demo` | Prueba la API en marcha con fotos de prueba de DogFaceNet (necesita haber corrido el pipeline) |
| `make drift` | Revisa la deriva del tráfico |
| `make retrain` | Reentrena, evalúa y vuelve a registrar |
| `make up` | Arranca MLflow, la API y Prometheus con Docker |

## 8. API

| Ruta | Qué hace |
|---|---|
| `GET /` | La app web |
| `POST /compare` | Recibe `source`, `target` y `k`. Devuelve el top-k, si encontró el objetivo, su lugar, los recortes y los dos vectores. |
| `POST /search` | Recibe una foto y `k`. Devuelve los `k` perros más parecidos de la galería. |
| `POST /gallery` | Agrega una foto a la galería con un `dog_id` |
| `POST /feedback` | Guarda si el perro correcto apareció |
| `GET /health` | Estado, modelo y tamaño de la galería |
| `GET /metrics` | Métricas para Prometheus |

La documentación interactiva está en `/docs` (figura 11).

![Documentación interactiva de la API](docs/img/05-api-docs.jpg)

*Figura 11. Documentación interactiva de la API en `/docs`, generada por FastAPI.*

## 9. Limitaciones y uso responsable

- **Una coincidencia no es una prueba.** La app sugiere perros parecidos. Una persona debe confirmar.
- **Es lenta en CPU.** Recortar la cabeza tarda unos segundos por foto. Con GPU tarda 0.8 s en el Mac y unos 0.2 s en Yuca.
- **El benchmark puede ser optimista.** En PetFinder, las fotos de un perro suelen tener el mismo fondo.
  En una búsqueda real, la foto del perro perdido tendrá otro fondo.
- **Los datos no son de México.** PetFinder viene de Malasia y DogFaceNet de internet. Falta probar con
  fotos de perros de la calle de Hermosillo.
- **Privacidad.** La app no guarda las fotos que subes. El repo no incluye fotos de PetFinder.
- **La galería es de prueba.** Contiene perros de DogFaceNet, no perros perdidos reales.

## 10. Licencias y atribución

| Elemento | Licencia o condición |
|---|---|
| DogFaceNet [1], [2] (fotos de la galería y de ejemplo en `models/`) | CC-BY 4.0. Requiere citar a sus autores. |
| PetFinder [3] | Reglas de la competencia de Kaggle. Se usó para entrenar y evaluar; sus fotos no se publican. |
| DINOv2 [5] | Apache-2.0 |
| Grounding DINO [4] | Apache-2.0 |
| Código de este proyecto | Del autor del repositorio |

`models/provenance.json` registra qué datos y modelos produjeron el modelo publicado.

## 11. Referencias

Este documento sigue la guía de lenguaje claro de IEEE ProComm [9].

[1] G. Mougeot, D. Li, and S. Jia, "A deep learning approach for dog face verification and
recognition," in *PRICAI 2019: Trends in Artificial Intelligence* (Lecture Notes in Computer Science,
vol. 11672). Cham, Switzerland: Springer, 2019, pp. 418–430, doi: 10.1007/978-3-030-29894-4_34.

[2] G. Mougeot, "The DogFaceNet datasets," Zenodo, version 1, 2024, doi: 10.5281/zenodo.12578449.

[3] PetFinder.my, "PetFinder.my Adoption Prediction," Kaggle. [En línea]. Disponible:
<https://www.kaggle.com/competitions/petfinder-adoption-prediction>

[4] S. Liu *et al.*, "Grounding DINO: Marrying DINO with grounded pre-training for open-set object
detection," in *Computer Vision – ECCV 2024* (Lecture Notes in Computer Science). Cham, Switzerland:
Springer, 2024, pp. 38–55, doi: 10.1007/978-3-031-72970-6_3.

[5] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," arXiv:2304.07193,
2023, doi: 10.48550/arXiv.2304.07193.

[6] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, "ArcFace: Additive angular margin loss for deep face
recognition," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 4685–4694,
doi: 10.1109/CVPR.2019.00482.

[7] Iterative, "DVC: Data Version Control." [En línea]. Disponible: <https://dvc.org>

[8] MLflow Project, "MLflow." [En línea]. Disponible: <https://mlflow.org>

[9] IEEE Professional Communication Society, "Plain language." [En línea]. Disponible:
<https://procomm.ieee.org/communication-resources-for-engineers/other-topics/plain-language/>
