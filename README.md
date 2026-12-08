# Predicción de abandono de clientes

Este proyecto busca predecir qué cantidad de clientes de una empresa de telecomunicaciones podrían abandonar el servicio.

Para eso, se utilizan datos históricos de clientes, se analizan sus características, y se entrenan distintos modelos de Machine Learning para comparar sus resultados y elegir el más adecuado.

Además se desarrolló una API que permite enviar los datos de un cliente y obtener una predicción sobre la posibilidad de abandono. Esa API está empaquetada en una imagen de Docker, se publica de forma automática, y se ejecuta en un servidor Linux.

## Enlaces del proyecto

| Qué | Dónde |
|---|---|
| Código | https://github.com/santiagoham/proyecto_churn |
| Datos, experimentos, y modelos (DagsHub) | https://dagshub.com/santiagoham/proyecto_churn |
| Runs de MLflow | https://dagshub.com/santiagoham/proyecto_churn/experiments |
| Modelo registrado (Model Registry) | https://dagshub.com/santiagoham/proyecto_churn/models/customer-churn-classifier |
| Ejecuciones del workflow (GitHub Actions) | https://github.com/santiagoham/proyecto_churn/actions |
| Imagen de Docker (GHCR) | https://github.com/users/santiagoham/packages/container/package/proyecto_churn |

## Problema de negocio y objetivo del modelo

Una empresa de telecomunicaciones quiere detectar a tiempo a los clientes que tienen riesgo de irse, para poder ofrecerles una acción de retención antes de perderlos.

- **Tipo de problema:** clasificación binaria.
- **Variable a predecir:** `Churn` (`Yes` si el cliente abandona, `No` si se queda).
- **Resultado principal:** la probabilidad de que el cliente abandone.
- **Resultado derivado:** un nivel de riesgo (`LOW`, `MEDIUM` o `HIGH`).

Quedan fuera del alcance el CRM y las acciones comerciales que se hagan después de la predicción. La API solo devuelve la predicción, y otro sistema podría usarla.

## Estructura del proyecto

```text
proyecto_churn/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   ├── model_loader.py
│   └── inference.py
├── data/
│   └── raw/
├── models/
├── monitoring/
│   ├── generate_drift_report.py
│   ├── requirements-monitoring.txt
│   ├── drift_report.html
│   └── drift_summary.json
├── notebooks/
│   ├── analisis.ipynb
│   └── preparacion.ipynb
├── reports/
├── src/
│   └── training/
│       └── train.py
├── tests/
│   ├── conftest.py
│   ├── datos_prueba.py
│   ├── test_api.py
│   ├── test_data_schema.py
│   ├── test_model_loader.py
│   ├── test_predictor.py
│   ├── test_preprocessing.py
│   └── test_smoke.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── compose.yaml
├── dvc.yaml
├── pytest.ini
├── requirements.txt
├── requirements-api.txt
└── README.md
```

- `.github/workflows/`: contiene el workflow de GitHub Actions.
- `app/`: contiene la API. `main.py` define los endpoints, `schemas.py` los datos de entrada y salida, `model_loader.py` la carga del modelo e `inference.py` la predicción.
- `data/raw/`: contiene el dataset original, versionado con DVC.
- `models/`: guarda el modelo entrenado y el archivo que lo identifica (`model_info.json`).
- `monitoring/`: contiene el análisis de drift con Evidently y su reporte.
- `notebooks/`: contiene los análisis y la preparación de los datos.
- `reports/`: guarda las métricas de los modelos.
- `src/training/`: contiene el código para enternar y comparar los modelos.
- `tests/`: contiene las pruebas automáticas.
- `requirements.txt`: todas las dependencias del proyecto (entrenamiento, pruebas y API).
- `requirements-api.txt`: solo las dependencias que necesita la API. Es la que usa la imagen de Docker, para que sea más liviana.

## Instalación

Para ejecutar el proyecto, es necesario tener Python, Git, y Docker instalados.

Primero, clonar el repositorio:

```powershell
git clone https://github.com/santiagoham/proyecto_churn.git
cd proyecto_churn
```

Después, crear y activar un entorno virtual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Por último, instalar las dependencias:

```powershell
pip install -r requirements.txt
```

## Datos y credenciales

El dataset utilizado se encuentra guardado en DagsHub y está versionado con DVC. El archivo es:

```text
data/raw/customer_churn_historical.csv
```

Tiene 7043 filas y 21 columnas. La columna `customerID` es solo un identificador, por lo que no se usa para predecir.

Para descargar los datos (y el modelo ya entrenado) hace falta tener acceso a DagsHub. Las credenciales se guardan solo en la computadora de cada persona, en un archivo que Git no sube (`.dvc/config.local`). En PowerShell:

```powershell
dvc remote modify --local origin auth basic
dvc remote modify --local origin user santiagoham
dvc remote modify --local origin password <token>
dvc pull
```

Donde `<token>` es un token personal de DagsHub. Ningún token ni contraseña se guarda en el repositorio ni en la imagen de Docker.

Estas son las variables de entorno que se usan en el proyecto:

| Variable | Para qué sirve | Obligatoria |
|---|---|---|
| `MLFLOW_TRACKING_URI` | Dirección del servidor MLflow en DagsHub. Si no se define, MLflow guarda todo en la computadora. | Para entrenar y registrar en DagsHub |
| `MLFLOW_TRACKING_USERNAME` | Usuario de DagsHub. | Con MLflow remoto |
| `MLFLOW_TRACKING_PASSWORD` | Token de DagsHub. | Con MLflow remoto |
| `MODEL_OWNER` | Responsable del modelo que se registra. Por defecto `santiagoham`. | No |
| `MODEL_PATH` | Ruta del modelo que carga la API. | No |
| `MODEL_INFO_PATH` | Ruta del archivo `model_info.json`. | No |
| `LOG_LEVEL` | Nivel de detalle de los logs de la API. Por defecto `INFO`. | No |

Ejemplo para configurar MLflow en PowerShell (las variables duran mientras la terminal esté abierta):

```powershell
$env:MLFLOW_TRACKING_URI = "https://dagshub.com/santiagoham/proyecto_churn.mlflow"
$env:MLFLOW_TRACKING_USERNAME = "santiagoham"
$env:MLFLOW_TRACKING_PASSWORD = "<token>"
```

## Preparación de los datos

- Los datos se separan en tres partes: entrenamiento (60 %), validación (20 %), y prueba (20 %). La separación mantiene la proporción de clientes que abandonan en cada parte y usa una semilla fija (`42`), así que se obtiene siempre el mismo resultado.
- El conjunto de prueba queda aparte y se usa una sola vez, al final, para evaluar el modelo elegido.
- El preprocesamiento forma parte de un `Pipeline` de scikit-learn: completa los valores que faltan, escala las variables numéricas, y convierte las categóricas con One-Hot. Como el preprocesamiento y el modelo se guardan juntos, la API aplica exactamente las mismas transformaciones que el entrenamiento.

## Entrenamiento

Para entrenar y comparar los modelos, ejecutar desde la carpeta principal (con las variables de MLflow ya configuradas):

```powershell
python -m src.training.train
```

También se puede ejecutar con DVC, que además guarda el registro de qué datos y qué código generaron el modelo:

```powershell
dvc repro
```

Conviene hacer un commit antes de entrenar. Cada Run de MLflow guarda el commit de Git con el que se entrenó, y si había cambios sin guardar queda marcado como `git_dirty`.

Se comparan tres tipos de modelos: un baseline (`DummyClassifier`), la Regresión Logística y el Random Forest. En total se registran siete Runs: seis de comparación (con variantes de la Regresión Logística y del Random Forest) y uno final con el modelo elegido.

El entrenamiento genera estos archivos:

- `models/churn_pipeline.joblib`: el modelo con su preprocesamiento.
- `models/model_info.json`: los datos que identifican al modelo (versión, Run de origen, commit, versión del dataset, y umbrales de riesgo).
- `reports/metrics.json`: las métricas de los modelos.

## Resultados

Los seis modelos de comparación se evaluaron con el conjunto de validación:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.737 | 0.000 | 0.000 | 0.000 | 0.500 |
| Regresión Logística | 0.797 | 0.657 | 0.480 | 0.555 | 0.821 |
| Regresión Logística C=0.5 | 0.796 | 0.653 | 0.477 | 0.551 | 0.822 |
| Random Forest | 0.774 | 0.608 | 0.402 | 0.484 | 0.797 |
| Random Forest 200 árboles | 0.771 | 0.598 | 0.402 | 0.481 | 0.797 |
| Random Forest profundidad 8 | 0.789 | 0.668 | 0.396 | 0.497 | 0.810 |

Se eligió la Regresión Logística (con sus valores por defecto) por estas razones:

- Es la que detecta más clientes que abandonan (Recall de 0.480) y la que tiene mejor F1 (0.555).
- Su ROC-AUC (0.821) es prácticamente igual al de la variante con `C=0.5` (0.822), así que no había motivo para cambiarla.
- Es un modelo más simple que el Random Forest y más fácil de explicar.

Después de elegirla, se volvió a entrenar con los datos de entrenamiento y validación juntos, y se evaluó una sola vez con el conjunto de prueba:

| Modelo final | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regresión Logística | 0.794 | 0.663 | 0.449 | 0.535 | 0.812 |

### Qué pasa con los falsos negativos

Un falso negativo es clasificar como estable a un cliente que en realidad estaba por irse. Es el error más caro para la empresa: el modelo no avisa, nadie intenta retener al cliente y se pierde. En cambio, un falso positivo significa contactar a un cliente que no se iba a ir, lo que tiene un costo bastante menor.

Por eso no alcanza con mirar la Accuracy. El baseline, que dice siempre que nadie abandona, tiene 0.737 de Accuracy sin detectar a ningún cliente. Se mira el Recall (cuántos de los que se van detecta el modelo), la Precision (cuántas de sus alarmas son correctas), el F1 que combina las dos, y el ROC-AUC, que indica qué tan bien ordena a los clientes según su riesgo.

Con un Recall de 0.449, el modelo todavía deja sin detectar a más de la mitad de los clientes que abandonan. Es el punto más débil y se comenta en las limitaciones.

## MLflow, DagsHub y Model Registry

Se utiliza MLflow, con DagsHub como servidor, para registrar los entrenamientos. Cada Run guarda sus parámetros, métricas y modelo, y además:

- `git_sha`: el commit del código usado.
- `git_dirty`: si había cambios sin guardar.
- `dataset_version`: la versión del dataset (el hash que guarda DVC).
- `semilla_particion`: la semilla usada para separar los datos.

El modelo final se registra en el Model Registry con el nombre `customer-churn-classifier`. Cada entrenamiento crea una versión nueva que recibe el alias `candidate` y estas etiquetas: `owner`, `dataset_version`, `git_commit`, `primary_metric`, `secondary_metric`, `threshold`, `positive_class`, `schema_version`, `model_sha256`, y `decision_note`.

## Cómo saber de dónde salió una predicción

La API no tiene la versión del modelo escrita a mano. La toma de `models/model_info.json` y, cuando arranca, comprueba que el hash del archivo del modelo coincida con el que quedó registrado. Si no coincide, no carga el modelo.

| Pregunta | Dónde se responde |
|---|---|
| ¿Qué versión del modelo respondió? | Campo `model_version` de `/predict` y de `/health`. |
| ¿De qué Run de MLflow salió? | Campo `run_id` de `/health`. |
| ¿Con qué código se entrenó? | Etiqueta `git_sha` del Run, o `git_commit` de la versión en el Model Registry. |
| ¿Con qué datos? | Etiqueta `dataset_version` del Run. Coincide con el hash del archivo `.dvc` de ese commit. |
| ¿Qué versión de la aplicación está corriendo? | El tag de la imagen de Docker (por ejemplo `1.0.0`). Cada tag sale de un commit, y la imagen también tiene un tag con ese commit (`sha-...`). |

Para ver todos los datos del modelo que está corriendo en el servidor (versión, Run, commit, versión del dataset y hash), sin salir de la carpeta `~/churn-api`:

```bash
docker compose exec api cat models/model_info.json
```

## API de predicción

Se desarrolló una API con FastAPI para obtener predicciones utilizando el modelo seleccionado. El modelo se carga una sola vez, al iniciar la aplicación.

La API cuenta con dos endpoints:

- `GET /health`: permite comprobar que la API está funcionando y que el modelo está cargado.
- `POST /predict`: recibe los datos de un cliente y devuelve una predicción.

### Endpoint `GET /health`

Si el modelo está cargado, responde con código `200`:

```json
{
    "status": "ok",
    "model_loaded": true,
    "model_name": "customer-churn-classifier",
    "model_version": "1",
    "run_id": "05e53120b2fc422a8defb28c9db81673"
}
```

Si el modelo no se pudo cargar (por ejemplo, porque falta el archivo o no coincide el hash), la API sigue funcionando pero responde con código `503` y `status: "unavailable"`.

### Endpoint `POST /predict`

Recibe un JSON con los datos del cliente. Todos los campos son obligatorios, menos `TotalCharges`, que puede omitirse o enviarse como `null`. Los números deben enviarse como números (no como texto), y no se aceptan campos que no figuren en esta lista, como `customerID`.

| Campo | Valores permitidos |
|---|---|
| `gender` | `Female`, `Male` |
| `SeniorCitizen` | `0`, `1` |
| `Partner`, `Dependents`, `PaperlessBilling`, `PhoneService` | `Yes`, `No` |
| `tenure` | número entero de `0` a `72` |
| `MultipleLines` | `Yes`, `No`, `No phone service` |
| `InternetService` | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | `Yes`, `No`, `No internet service` |
| `Contract` | `Month-to-month`, `One year`, `Two year` |
| `PaymentMethod` | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | número mayor que `0` |
| `TotalCharges` | número mayor o igual que `0`, o `null` |

Ejemplo de solicitud en PowerShell:

```powershell
$datos = @'
{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0
}
'@

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $datos
```

La respuesta incluye:

- `prediction`: resultado de la predicción (`CHURN` o `NO_CHURN`).
- `probability`: probabilidad estimada de abandono.
- `risk_level`: nivel de riesgo (`LOW`, `MEDIUM` o `HIGH`).
- `model_version`: versión del modelo utilizado.
- `request_id`: identificador único de la solicitud.

Ejemplo de respuesta:

```json
{
    "prediction": "CHURN",
    "probability": 0.8319,
    "risk_level": "HIGH",
    "model_version": "1",
    "request_id": "b54b8fa7-73d9-4c4c-bf8f-2cf47c9114b9"
}
```

### Códigos de respuesta

| Código | Cuándo ocurre |
|---|---|
| `200` | La predicción se hizo correctamente. |
| `422` | Los datos enviados no son válidos: falta un campo, sobra uno, el tipo es incorrecto, la categoría no existe o el valor está fuera de rango. La respuesta indica cuál es el problema. |
| `500` | Hubo un error interno al predecir. La respuesta incluye el `request_id`, y el detalle del error queda en los logs. |
| `503` | El modelo no está disponible. |

### Niveles de riesgo

La API utiliza los siguientes valores para clasificar el riesgo:

- **LOW:** probabilidad menor a 0.40.
- **MEDIUM:** probabilidad desde 0.40 hasta menos de 0.70.
- **HIGH:** probabilidad igual o superior a 0.70.

Estos valores se utilizan como criterios de segmentación y no como umbrales optimizados estadísticamente. La idea es que `HIGH` agrupe a los clientes que primero deberían recibir una acción de retención, `MEDIUM` a los que conviene seguir de cerca, y `LOW` al resto. Los umbrales se guardan en `models/model_info.json`, junto con el modelo, y están cubiertos por las pruebas.

El campo `prediction` sale de la regla del modelo (CHURN si la probabilidad es 0.5 o más), y `risk_level` usa los umbrales de arriba. Por eso un cliente con probabilidad entre 0.40 y 0.50 puede tener `NO_CHURN` y a la vez riesgo `MEDIUM`.

### Ejecutar la API sin Docker

Para que arranque, tienen que existir `models/churn_pipeline.joblib` y `models/model_info.json` (se obtienen con `dvc pull`). Desde la carpeta principal:

```powershell
uvicorn app.main:app --reload
```

La documentación de la API está disponible en:

```text
http://127.0.0.1:8000/docs
```

## Pruebas

Se utilizan pruebas automáticas con pytest. Para ejecutarlas:

```powershell
python -m pytest -v
```

Son 52 pruebas. No necesitan el modelo real: usan datos inventados y un modelo chico entrenado con el mismo preprocesamiento. Por eso se pueden ejecutar justo después de clonar el repositorio e instalar las dependencias.

| Archivo | Qué comprueba |
|---|---|
| `test_data_schema.py` | Que los datos que acepta la API coincidan con las columnas del modelo, y que el dataset real tenga lo esperado. |
| `test_preprocessing.py` | El pipeline con valores faltantes y categorías nuevas, y que la separación de los datos sea reproducible y sin mezclas. |
| `test_model_loader.py` | La carga del modelo y los errores (archivo inexistente, hash distinto, información incompleta, umbrales inválidos). |
| `test_predictor.py` | Los niveles de riesgo y la forma de la respuesta de la predicción. |
| `test_api.py` | Los endpoints `/health` y `/predict`, los errores `422`, `500` y `503`, el `request_id` y la documentación. |
| `test_smoke.py` | Un recorrido completo con el modelo real. Se omite si no se descargaron los archivos con `dvc pull`. |

## Ejecución local con Docker Compose

Primero hay que tener el modelo en la carpeta `models/` (con `dvc pull`), porque la imagen lo incluye. Después, desde la carpeta principal:

```powershell
docker compose up -d --build
docker compose ps
```

Cuando el estado diga `healthy`, la API responde en `http://127.0.0.1:8000`. Para apagarla:

```powershell
docker compose down
```

La imagen se arma con `Dockerfile`: parte de Python 3.13, instala `requirements-api.txt`, copia la carpeta `app/` y el modelo, y arranca la API con Uvicorn. El archivo `.dockerignore` deja afuera los datos, los notebooks, los tests, y cualquier archivo con credenciales.

## CI/CD con GitHub Actions

El workflow está en `.github/workflows/ci.yml` y se ejecuta en tres casos: al subir cambios a `master`, en los pull requests, y al crear un tag de versión (`v1.0.0`, por ejemplo).

Tiene dos etapas:

1. **tests:** instala las dependencias en un servidor limpio y ejecuta `pytest`. Si falla alguna prueba, el workflow se detiene y no pasa a la etapa siguiente.
2. **imagen:** descarga el modelo desde DagsHub con `dvc pull`, construye la imagen de Docker y comprueba que el contenedor arranque y responda en `/health`. Si el workflow se ejecutó por un tag de versión, además inicia sesión en GHCR y publca la imagen.

El token de DagsHub no está en el código: se guarda como secreto del repositorio (`DAGSHUB_TOKEN`, en *Settings → Secrets and variables → Actions*), y el workflow lo usa solo mientras corre. Para publicar en GHCR se usa el token que GitHub entrega automáticamente a cada ejecución.

La imagen se publica en GitHub Container Registry con este nombre:

```text
ghcr.io/santiagoham/proyecto_churn
```

La imagen es pública, porque no contiene datos ni credenciales, solo la API y el modelo. Cualquiera puede descargarla con `docker pull`, sin iniciar sesión.

Cada versión tiene dos tags explícitos: el número de versión (por ejemplo `1.0.0`), y el commit del que salió (`sha-xxxxxxx`). No se usa el tag `latest` porque no dice qué versión es.

Para publicar una versión nueva, se crea un tag sobre el commit que se quiere publicar y se sube a GitHub:

```powershell
git tag -a v1.0.0 -m "Versión 1.0.0"
git push origin v1.0.0
```

La versión final del proyecto es `v1.0.0`, y está registrada también como release en GitHub.

## Deployment en un servidor Linux

El servicio se ejecuta en un servidor Linux (Ubuntu Server 24.04) distinto de la computadora donde se desarrolló, con Docker Engine y Docker Compose. Es una máquina virtual en la nube. El puerto 8000 está abierto para consultar la API, y el acceso por SSH está limitado a una dirección IP.

### Instalar Docker en el servidor

Se hace una sola vez, siguiendo el método oficial de Docker para Ubuntu:

```bash
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
```

Después hay que cerrar la sesión y volver a entrar para poder usar `docker` sin `sudo`.

### Descargar la imagen (y cómo iniciar sesión si fuera privada)

Como la imagen es pública, el servidor puede descargarla directamente:

```bash
docker pull ghcr.io/santiagoham/proyecto_churn:1.0.0
```

Si en algún momento la imagen se hiciera privada, el servidor necesitaría iniciar sesión antes, con un token personal de GitHub (clásico) que tenga solamente el permiso `read:packages`. Para que el token no quede en el historial de comandos:

```bash
read -s -p "Pegá el token y apretá Enter: " CR_PAT; echo
echo "$CR_PAT" | docker login ghcr.io -u santiagoham --password-stdin
unset CR_PAT
```

### Configurar y arrancar

En el servidor se crea una carpeta con el archivo de Compose, que descarga la imagen de GHCR en lugar de construirla, y un archivo `.env` con la versión que se quiere ejecutar:

```bash
mkdir -p ~/churn-api && cd ~/churn-api

cat > compose.yaml <<'EOF'
services:
  api:
    image: ghcr.io/santiagoham/proyecto_churn:${IMAGE_TAG}
    container_name: churn-api
    ports:
      - "8000:8000"
    environment:
      LOG_LEVEL: ${LOG_LEVEL:-INFO}
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 10s
    restart: unless-stopped
EOF

echo "IMAGE_TAG=1.0.0" > .env
docker compose up -d
docker compose ps
```

El archivo `.env` queda solo en el servidor y no se sube al repositorio. Cuando el estado sea `healthy`, se puede probar desde cualquier computadora (reemplazando `<IP-del-servidor>`):

```powershell
Invoke-RestMethod -Uri "http://<IP-del-servidor>:8000/health"
```

### Actualizar a una versión nueva

Primero se publica la versión nueva (con un tag, como se explica en la sección de CI/CD). Después, en el servidor, se cambia la versión en `.env` y se vuelve a descargar y arrancar:

```bash
cd ~/churn-api
echo "IMAGE_TAG=<nueva-versión>" > .env
docker compose pull
docker compose up -d
docker compose logs --tail 5
```

En los logs tiene que aparecer la versión del modelo que se cargó. Si la versión nueva falla, se vuelve a poner la versión anterior en `.env` y se repiten `docker compose pull` y `docker compose up -d`.

### Cuando termina el trabajo

Para no dejar credenciales guardadas en el servidor: `docker logout ghcr.io`. Y para que la máquina virtual no siga gastando, se elimina desde el panel del proveedor.

## Monitoreo

### Logs y health check

La API deja en los logs el inicio del servicio (con la versión del modelo y el `run_id`), cada predicción y los errores. Cada solicitud de predicción tiene un `request_id`, el mismo que recibe quien llama a la API. Por ejemplo:

```text
INFO churn_api request_id=b54b8fa7-73d9-4c4c-bf8f-2cf47c9114b9 | prediction=CHURN probability=0.8319 risk_level=HIGH model_version=1 tiempo_ms=41.7
```

Para verlos: `docker compose logs`. Además, el contenedor consulta `/health` cada 30 segundos, y `docker compose ps` muestra si está `healthy`.

### Cómo se detectaría un problema

- **Servicio caído:** `docker compose ps` no mostraría el contenedor como `healthy` (o no figuraría), y una consulta a `/health` fallaría. Si el modelo no se cargó, `/health` responde `503`. Docker reinicia el contenedor solo si se cae (`restart: unless-stopped`).
- **Errores HTTP:** se ven en los logs. Las líneas con `500` o `503` indican problemas del servicio, y las `422` indican que alguien está mandando datos inválidos. El `request_id` que recibe quien llama sirve para encontrar el error exacto.
- **Aumento de latencia:** cada predicción registra `tiempo_ms`. En las pruebas hechas el tiempo está entre 40 y 90 ms. Si esos valores empiezan a subir de forma sostenida, hay que revisar el servidor.

En este proyecto la revisión se hace a mano. Para un entorno real habría que agregar alertas automáticas.

### Drift de los datos

El drift ocurre cuando los datos que llegan en producción dejan de parecerse a los datos con los que se entrenó el modelo. Para analizarlo se usa Evidently (versión 0.6.7). El script `monitoring/generate_drift_report.py` compara los datos de entrenamiento (referencia) con un lote que simula datos de producción. Ese lote sale de los clientes del conjunto de prueba, a los que se les cambiaron algunas características a propósito:

- la antigüedad (`tenure`) se multiplicó por 0.6, como si llegaran clientes más nuevos.
- el cargo mensual (`MonthlyCharges`) subió un 15 %, como si hubiera un aumento de precios.
- el 25 % de los clientes con otro tipo de contrato pasó a contrato mes a mes.
- el 20 % de los clientes con otro medio de pago pasó a cheque electrónico.

Evidently necesita versiones de NumPy y pandas más viejas que las del proyecto, por lo que el script se ejecuta dentro de un contenedor con Python 3.12 (con Docker abierto y desde la carpeta principal):

```powershell
docker run --rm -v "${PWD}:/work" -w /work python:3.12-slim sh -c "pip install -q -r monitoring/requirements-monitoring.txt && python monitoring/generate_drift_report.py"
```

Genera `monitoring/drift_report.html` (para abrir en el navegador) y `monitoring/drift_summary.json`.

**Resultado:** se compararon 5634 filas de referencia con 1409 del lote simulado. Evidently detectó drift en 3 de las 19 columnas (15,8 %):

| Columna | Test estadístico | Puntaje | ¿Drift? |
|---|---|---:|---|
| `tenure` | Wasserstein (normalizado) | 0.768 | Sí |
| `TotalCharges` | Wasserstein (normalizado) | 0.442 | Sí |
| `MonthlyCharges` | Wasserstein (normalizado) | 0.410 | Sí |
| `Contract` | Jensen-Shannon | 0.097 | No |
| `PaymentMethod` | Jensen-Shannon | 0.089 | No |
| Las otras 14 columnas | | menos de 0.05 | No |

**Cómo se interpreta:**

- El cambio más grande está en la antigüedad. `TotalCharges` no es un cambio independiente: se calcula con la antigüedad y el cargo mensual, por lo que cambia como consecuencia de los otros dos.
- `Contract` y `PaymentMethod` también se modificaron, pero quedaron por debajo del umbral de 0.1 que usa Evidently para las variables categóricas, así que no figuran como drift. Esto muestra que un cambio moderado puede pasar desapercibido con el umbral por defecto.
- Evidently solo declara drift en todo el dataset si cambia al menos la mitad de las columnas. Acá cambió el 15,8 %, por eso el resumen dice que no se detectó, aunque haya columnas importantes con cambios.
- La antigüedad y el tipo de contrato suelen estar muy relacionados con el abandono, por lo que un cambio en estas variables podría afectar la calidad de las predicciones.

**Qué se haría:** no reentrenar automáticamente. Detectar drift no significa que el modelo ande peor. Primero se investigaría si el cambio es real (por ejemplo, una campaña que trajo clientes nuevos o una suba de tarifas). Después, cuando se conozca qué pasó con esos clientes, se medirían el Recall y el ROC-AUC del modelo sobre ellos. Solo si esas métricas empeoran se evaluaría ajustar los umbrales de riesgo o reentrenar con datos más recientes.

## Runbook

Estos comandos se ejecutan en el servidor, dentro de la carpeta `~/churn-api`:

| Tarea | Comando |
|---|---|
| Levantar | `docker compose up -d` |
| Ver el estado | `docker compose ps` |
| Ver los logs | `docker compose logs` |
| Ver los últimos logs | `docker compose logs --tail 20` |
| Detener | `docker compose down` |
| Actualizar | `docker compose pull && docker compose up -d` |
| Comprobar que responde | `curl http://127.0.0.1:8000/health` |

Para actualizar a una versión nueva hay que cambiar antes el valor de `IMAGE_TAG` en el archivo `.env`.

## Limitaciones conocidas

- El Recall del modelo es bajo (0.449 en la prueba): una parte importante de los clientes que abandonan no se detecta. Una mejora posible sería usar un umbral de decisión menor a 0.5, mirando la curva Precision-Recall en validación, aceptando más falsos positivos.
- Los umbrales de riesgo (0.40 y 0.70) son criterios de segmentación y no se optimizaron con costos reales del negocio.
- El análisis de drift usa un lote simulado, no datos reales de producción, y la revisión se hace a mano. No hay alertas automáticas ni se guardan las predicciones para compararlas después.
- No se puede medir si el modelo empeora en producción, porque la API no recibe el resultado real (si el cliente finalmente se fue o no).
- El modelo viaja dentro de la imagen de Docker. Para usar un modelo nuevo hay que publicar una imagen nueva.
- La API no tiene autenticación ni HTTPS: cualquiera que conozca la dirección y el puerto puede consultarla.
- Hay un único servidor y un único contenedor, sin balanceo ni copias de respaldo.
- La parte de monitoreo (Evidently) usa versiones más viejas de NumPy y pandas, por lo que se ejecuta aparte, en un contenedor.