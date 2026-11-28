import os
import json
import hashlib
from pathlib import Path

import joblib


# Para localizar el modelo entrenado y la información que lo identifica
RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_MODELO = RUTA_BASE / "models" / "churn_pipeline.joblib"
RUTA_INFO_MODELO = RUTA_BASE / "models" / "model_info.json"

# Para definir los datos que debe tener la información del modelo
CAMPOS_OBLIGATORIOS = [
    "model_name",
    "model_version",
    "run_id",
    "git_commit",
    "dataset_version",
    "model_sha256",
    "thresholds"
]


# Para identificar los errores al cargar el modelo
class ErrorCargaModelo(Exception):
    pass


# Para obtener las rutas (se pueden cambiar con variables de entorno)
def obtener_rutas():
    ruta_modelo = Path(os.environ.get("MODEL_PATH", RUTA_MODELO))
    ruta_info = Path(os.environ.get("MODEL_INFO_PATH", RUTA_INFO_MODELO))
    return ruta_modelo, ruta_info


# Para calcular el hash de un archivo
def calcular_sha256(ruta):
    hash_archivo = hashlib.sha256()
    
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(8192), b""):
            hash_archivo.update(bloque)
    
    return hash_archivo.hexdigest()


# Para leer y validar la información del modelo
def cargar_info(ruta_info):
    if not Path(ruta_info).exists():
        raise ErrorCargaModelo(f"No existe el archivo {ruta_info}")
    
    try:
        with open(ruta_info) as archivo:
            info = json.load(archivo)
    except json.JSONDecodeError as error:
        raise ErrorCargaModelo(f"El archivo {ruta_info} no es válido") from error
    
    faltantes = [campo for campo in CAMPOS_OBLIGATORIOS if campo not in info]
    
    if faltantes:
        raise ErrorCargaModelo(f"Faltan campos en la información: {faltantes}")
    
    umbrales = info["thresholds"]
    
    if not (
        isinstance(umbrales, dict)
        and "medium" in umbrales
        and "high" in umbrales
        and 0 < umbrales["medium"] < umbrales["high"] <= 1
    ):
        raise ErrorCargaModelo("Los umbrales de riesgo no son válidos")
    
    return info


# Para cargar el modelo comprobando que corresponde a la información registrada
def cargar_modelo(ruta_modelo=None, ruta_info=None):
    ruta_modelo_defecto, ruta_info_defecto = obtener_rutas()
    ruta_modelo = Path(ruta_modelo or ruta_modelo_defecto)
    ruta_info = Path(ruta_info or ruta_info_defecto)
    
    info = cargar_info(ruta_info)
    
    if not ruta_modelo.exists():
        raise ErrorCargaModelo(f"No existe el archivo {ruta_modelo}")
    
    if calcular_sha256(ruta_modelo) != info["model_sha256"]:
        raise ErrorCargaModelo(
            "El modelo no coincide con la versión registrada en model_info.json"
        )
    
    try:
        modelo = joblib.load(ruta_modelo)
    except Exception as error:
        raise ErrorCargaModelo(f"No se pudo cargar {ruta_modelo}") from error
    
    return modelo, info
