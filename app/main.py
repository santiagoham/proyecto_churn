import os
import time
import logging
from uuid import uuid4
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.inference import a_dataframe, predecir
from app.model_loader import ErrorCargaModelo, cargar_modelo
from app.schemas import (
    DatosCliente,
    ErrorResponse,
    HealthResponse,
    PredictionResponse
)


# Para registrar lo que ocurre en la aplicación
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("churn_api")

# Para almacenar el modelo cargado y la información que lo identifica
ml = {}


# Para cargar el modelo al iniciar la aplicación
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        modelo, info = cargar_modelo()
        ml["model"] = modelo
        ml["info"] = info
        logger.info(
            "Servicio iniciado | model_version=%s run_id=%s",
            info["model_version"], info["run_id"]
        )
    except ErrorCargaModelo as error:
        logger.error("No se pudo cargar el modelo: %s", error)
    
    yield
    ml.clear()


# Para crear la aplicación
app = FastAPI(
    title="API de predicción de abandono de clientes",
    description="Servicio para predecir el abandono de clientes.",
    version="1.0.0",
    lifespan=lifespan
)


# Para comprobar que la API está funcionando y que el modelo está cargado
@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Modelo no disponible"}}
)
def health():
    if "model" not in ml:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "model_loaded": False,
                "model_name": None,
                "model_version": None,
                "run_id": None
            }
        )
    
    info = ml["info"]
    
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": info["model_name"],
        "model_version": str(info["model_version"]),
        "run_id": info["run_id"]
    }


# Para realizar una predicción
@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"description": "Los datos enviados no son válidos"},
        500: {"model": ErrorResponse, "description": "Error interno"},
        503: {"model": ErrorResponse, "description": "Modelo no disponible"}
    }
)
def predict(datos: DatosCliente):
    request_id = str(uuid4())
    inicio = time.perf_counter()
    
    if "model" not in ml:
        logger.error("request_id=%s | Modelo no disponible", request_id)
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no disponible (request_id={request_id})"
        )
    
    info = ml["info"]
    
    try:
        resultado = predecir(
            ml["model"], a_dataframe(datos), info["thresholds"]
        )
    except Exception:
        logger.exception("request_id=%s | Error al realizar la predicción", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Error interno al realizar la predicción (request_id={request_id})"
        )
    
    tiempo_ms = (time.perf_counter() - inicio) * 1000
    
    logger.info(
        "request_id=%s | prediction=%s probability=%s risk_level=%s "
        "model_version=%s tiempo_ms=%.1f",
        request_id, resultado["prediction"], resultado["probability"],
        resultado["risk_level"], info["model_version"], tiempo_ms
    )
    
    return {
        **resultado,
        "model_version": str(info["model_version"]),
        "request_id": request_id
    }
