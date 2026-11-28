import pytest

from app.inference import a_dataframe, calcular_nivel_riesgo, predecir
from app.schemas import DatosCliente
from tests.datos_prueba import COLUMNAS_CLIENTE


UMBRALES = {"medium": 0.40, "high": 0.70}


# Para comprobar los niveles de riesgo según la probabilidad
@pytest.mark.parametrize(
    "probabilidad, riesgo_esperado",
    [
        (0.0, "LOW"),
        (0.3999, "LOW"),
        (0.40, "MEDIUM"),
        (0.6999, "MEDIUM"),
        (0.70, "HIGH"),
        (1.0, "HIGH")
    ]
)
def test_calcular_nivel_riesgo(probabilidad, riesgo_esperado):
    assert calcular_nivel_riesgo(probabilidad, 0.40, 0.70) == riesgo_esperado


# Para comprobar que los datos validados se convierten en una fila con las columnas del modelo
def test_a_dataframe_una_fila_con_las_columnas_del_modelo(datos_cliente):
    df = a_dataframe(DatosCliente(**datos_cliente))
    
    assert len(df) == 1
    assert set(df.columns) == set(COLUMNAS_CLIENTE)


# Para comprobar el contrato de la predicción con el pipeline completo
def test_predecir_devuelve_el_contrato_esperado(pipeline_prueba, datos_cliente):
    df = a_dataframe(DatosCliente(**datos_cliente))
    
    resultado = predecir(pipeline_prueba, df, UMBRALES)
    
    assert set(resultado) == {"prediction", "probability", "risk_level"}
    assert resultado["prediction"] in ["CHURN", "NO_CHURN"]
    assert isinstance(resultado["probability"], float)
    assert 0 <= resultado["probability"] <= 1
    assert resultado["risk_level"] in ["LOW", "MEDIUM", "HIGH"]


# Para comprobar que la predicción funciona cuando TotalCharges no se informa
def test_predecir_con_total_charges_nulo(pipeline_prueba, datos_cliente):
    datos_cliente["TotalCharges"] = None
    df = a_dataframe(DatosCliente(**datos_cliente))
    
    resultado = predecir(pipeline_prueba, df, UMBRALES)
    
    assert 0 <= resultado["probability"] <= 1


# Para comprobar que se usa la probabilidad de la clase positiva aunque cambie el orden de las clases
def test_predecir_usa_la_clase_positiva(datos_cliente):
    class ModeloClasesInvertidas:
        classes_ = [1, 0]
        
        def predict(self, datos):
            return [1]
        
        def predict_proba(self, datos):
            return [[0.9, 0.1]]
    
    df = a_dataframe(DatosCliente(**datos_cliente))
    
    resultado = predecir(ModeloClasesInvertidas(), df, UMBRALES)
    
    assert resultado["probability"] == 0.9
    assert resultado["risk_level"] == "HIGH"
