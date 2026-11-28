import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.main import app
from app.model_loader import calcular_sha256
from src.training.train import crear_preprocesamiento
from tests.datos_prueba import crear_datos_prueba


# Para utilizar los mismos datos en las pruebas
@pytest.fixture
def datos_cliente():
    return {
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


# Para disponer de un conjunto de datos de entrenamiento de prueba
@pytest.fixture(scope="session")
def datos_entrenamiento():
    return crear_datos_prueba()


# Para entrenar un pipeline pequeño con el mismo preprocesamiento del proyecto
@pytest.fixture(scope="session")
def pipeline_prueba(datos_entrenamiento):
    X = datos_entrenamiento.drop(columns=["Churn", "customerID"])
    y = datos_entrenamiento["Churn"].map({"Yes": 1, "No": 0})
    
    pipeline = Pipeline([
        ("preprocesamiento", crear_preprocesamiento(X)),
        ("modelo", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X, y)
    
    return pipeline


# Para guardar el pipeline de prueba y la información que lo identifica
@pytest.fixture(scope="session")
def archivos_modelo(pipeline_prueba, tmp_path_factory):
    carpeta = tmp_path_factory.mktemp("modelo")
    ruta_modelo = carpeta / "churn_pipeline.joblib"
    ruta_info = carpeta / "model_info.json"
    
    joblib.dump(pipeline_prueba, ruta_modelo)
    
    info = {
        "model_name": "customer-churn-classifier",
        "model_version": "7",
        "alias": "candidate",
        "run_id": "run-de-prueba-123",
        "git_commit": "commit-de-prueba",
        "git_dirty": False,
        "dataset_version": "dataset-de-prueba",
        "model_sha256": calcular_sha256(ruta_modelo),
        "schema_version": "1.0",
        "positive_class": "Yes",
        "thresholds": {"medium": 0.40, "high": 0.70}
    }
    
    with open(ruta_info, "w") as archivo:
        json.dump(info, archivo)
    
    return ruta_modelo, ruta_info, info


# Para iniciar la aplicación con el modelo de prueba
@pytest.fixture
def client(monkeypatch, archivos_modelo):
    ruta_modelo, ruta_info, _ = archivos_modelo
    monkeypatch.setenv("MODEL_PATH", str(ruta_modelo))
    monkeypatch.setenv("MODEL_INFO_PATH", str(ruta_info))
    
    with TestClient(app) as cliente:
        yield cliente


# Para iniciar la aplicación cuando el modelo no está disponible
@pytest.fixture
def client_sin_modelo(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_existe.joblib"))
    monkeypatch.setenv("MODEL_INFO_PATH", str(tmp_path / "no_existe.json"))
    
    with TestClient(app) as cliente:
        yield cliente


# Para crear un modelo falso con una probabilidad conocida
@pytest.fixture
def crear_modelo_falso():
    def crear(probabilidad, prediccion=None):
        if prediccion is None:
            prediccion = int(probabilidad >= 0.5)
        
        class ModeloPrueba:
            classes_ = [0, 1]
            
            def predict(self, datos):
                return [prediccion]
            
            def predict_proba(self, datos):
                return [[1 - probabilidad, probabilidad]]
        
        return ModeloPrueba()
    
    return crear
