import uuid

import pytest

from app.main import ml


# Para comprobar que /health informa el estado y la versión del modelo
def test_health(client, archivos_modelo):
    _, _, info = archivos_modelo
    
    respuesta = client.get("/health")
    
    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": info["model_name"],
        "model_version": info["model_version"],
        "run_id": info["run_id"]
    }


# Para comprobar que /health avisa cuando el modelo no está disponible
def test_health_sin_modelo(client_sin_modelo):
    respuesta = client_sin_modelo.get("/health")
    
    assert respuesta.status_code == 503
    assert respuesta.json()["status"] == "unavailable"
    assert respuesta.json()["model_loaded"] is False


# Para comprobar que la API realiza una predicción correctamente
def test_predict(client, datos_cliente, archivos_modelo):
    _, _, info = archivos_modelo
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 200
    
    resultado = respuesta.json()
    
    assert set(resultado) == {
        "prediction", "probability", "risk_level", "model_version", "request_id"
    }
    assert resultado["prediction"] in ["CHURN", "NO_CHURN"]
    assert isinstance(resultado["probability"], float)
    assert 0 <= resultado["probability"] <= 1
    assert resultado["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert resultado["model_version"] == info["model_version"]
    assert uuid.UUID(resultado["request_id"])


# Para comprobar que cada solicitud recibe un identificador distinto
def test_predict_request_id_distinto_en_cada_solicitud(client, datos_cliente):
    primera = client.post("/predict", json=datos_cliente).json()
    segunda = client.post("/predict", json=datos_cliente).json()
    
    assert primera["request_id"] != segunda["request_id"]


# Para comprobar que la API acepta TotalCharges nulo
def test_predict_total_charges_nulo(client, datos_cliente):
    datos_cliente["TotalCharges"] = None
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 200


# Para comprobar la conversión de las predicciones numéricas
@pytest.mark.parametrize(
    "prediccion, resultado_esperado",
    [
        (0, "NO_CHURN"),
        (1, "CHURN")
    ]
)
def test_predict_conversion_prediccion(
    client, crear_modelo_falso, datos_cliente,
    prediccion, resultado_esperado
):
    modelo = crear_modelo_falso(0.7, prediccion)
    ml["model"] = modelo
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 200
    assert respuesta.json()["prediction"] == resultado_esperado


# Para comprobar los niveles de riesgo según la probabilidad
@pytest.mark.parametrize(
    "probabilidad, riesgo_esperado",
    [
        (0.3999, "LOW"),
        (0.40, "MEDIUM"),
        (0.6999, "MEDIUM"),
        (0.70, "HIGH")
    ]
)
def test_predict_nivel_riesgo(
    client, crear_modelo_falso, datos_cliente,
    probabilidad, riesgo_esperado
):
    ml["model"] = crear_modelo_falso(probabilidad)
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 200
    assert respuesta.json()["risk_level"] == riesgo_esperado


# Para comprobar que /predict responde 503 si el modelo no está disponible
def test_predict_sin_modelo(client_sin_modelo, datos_cliente):
    respuesta = client_sin_modelo.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 503
    assert "Modelo no disponible" in respuesta.json()["detail"]


# Para comprobar que un fallo del modelo devuelve 500 y no expone detalles internos
def test_predict_error_interno_devuelve_500(client, datos_cliente):
    class ModeloConError:
        classes_ = [0, 1]
        
        def predict(self, datos):
            raise RuntimeError("detalle interno secreto")
        
        def predict_proba(self, datos):
            raise RuntimeError("detalle interno secreto")
    
    ml["model"] = ModeloConError()
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 500
    assert "request_id" in respuesta.json()["detail"]
    assert "secreto" not in respuesta.text


# Para comprobar que la API rechaza datos con un formato incorrecto
def test_predict_datos_invalidos(client, datos_cliente):
    datos_cliente["tenure"] = "doce"
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API no convierte en silencio los tipos incorrectos
def test_predict_rechaza_numero_enviado_como_texto(client, datos_cliente):
    datos_cliente["MonthlyCharges"] = "85.5"
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API rechaza categorías inexistentes
def test_predict_categoria_invalida(client, datos_cliente):
    datos_cliente["InternetService"] = "Fibra"
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API rechaza valores fuera de rango
@pytest.mark.parametrize(
    "campo, valor",
    [
        ("tenure", 80),
        ("tenure", -1),
        ("MonthlyCharges", 0),
        ("MonthlyCharges", -10.0),
        ("TotalCharges", -5.0),
        ("SeniorCitizen", 2)
    ]
)
def test_predict_valores_fuera_de_rango(client, datos_cliente, campo, valor):
    datos_cliente[campo] = valor
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API rechaza solicitudes sin un campo obligatorio
def test_predict_campo_faltante(client, datos_cliente):
    del datos_cliente["Contract"]
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API rechaza campos que no forman parte del contrato
def test_predict_campo_desconocido(client, datos_cliente):
    datos_cliente["customerID"] = "7590-VHVEG"
    
    respuesta = client.post("/predict", json=datos_cliente)
    
    assert respuesta.status_code == 422


# Para comprobar que la API rechaza solicitudes vacías o con JSON incorrecto
def test_predict_cuerpo_vacio_o_incorrecto(client):
    vacio = client.post("/predict", json={})
    incorrecto = client.post(
        "/predict",
        content="esto no es json",
        headers={"Content-Type": "application/json"}
    )
    
    assert vacio.status_code == 422
    assert incorrecto.status_code == 422


# Para comprobar que la documentación de la API está disponible
def test_documentacion_disponible(client):
    docs = client.get("/docs")
    openapi = client.get("/openapi.json")
    
    assert docs.status_code == 200
    assert openapi.status_code == 200
    assert "/predict" in openapi.json()["paths"]
    assert "/health" in openapi.json()["paths"]
