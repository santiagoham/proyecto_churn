from pathlib import Path

import pandas as pd
import pytest

from app.schemas import DatosCliente
from tests.datos_prueba import COLUMNAS_CLIENTE


RUTA_DATOS = Path("data/raw/customer_churn_historical.csv")


# Para comprobar que el contrato de la API coincide con las columnas del modelo
def test_contrato_api_coincide_con_columnas_del_modelo():
    assert set(DatosCliente.model_fields) == set(COLUMNAS_CLIENTE)


# Para comprobar que los datos de prueba tienen las columnas esperadas
def test_datos_de_prueba_tienen_columnas_requeridas(datos_entrenamiento):
    columnas_esperadas = set(COLUMNAS_CLIENTE) | {"Churn", "customerID"}
    
    assert columnas_esperadas.issubset(datos_entrenamiento.columns)


# Para comprobar que el dataset real tiene las columnas requeridas
@pytest.mark.skipif(not RUTA_DATOS.exists(), reason="Falta ejecutar dvc pull")
def test_dataset_real_tiene_columnas_requeridas():
    df = pd.read_csv(RUTA_DATOS)
    columnas_esperadas = set(COLUMNAS_CLIENTE) | {"Churn", "customerID"}
    
    assert columnas_esperadas.issubset(df.columns)


# Para comprobar que la variable objetivo del dataset real solo tiene Yes y No
@pytest.mark.skipif(not RUTA_DATOS.exists(), reason="Falta ejecutar dvc pull")
def test_dataset_real_variable_objetivo_valida():
    df = pd.read_csv(RUTA_DATOS)
    
    assert set(df["Churn"].dropna().unique()) == {"Yes", "No"}
