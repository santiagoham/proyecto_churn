from pathlib import Path

import pytest

from app.inference import a_dataframe, predecir
from app.model_loader import cargar_modelo
from app.schemas import DatosCliente


RUTA_MODELO = Path("models/churn_pipeline.joblib")
RUTA_INFO = Path("models/model_info.json")


# Para comprobar el flujo completo con el modelo real entrenado
@pytest.mark.skipif(
    not (RUTA_MODELO.exists() and RUTA_INFO.exists()),
    reason="Falta ejecutar dvc pull o dvc repro"
)
def test_smoke_flujo_completo_con_el_modelo_real(datos_cliente):
    modelo, info = cargar_modelo(RUTA_MODELO, RUTA_INFO)
    
    df = a_dataframe(DatosCliente(**datos_cliente))
    resultado = predecir(modelo, df, info["thresholds"])
    
    assert resultado["prediction"] in ["CHURN", "NO_CHURN"]
    assert 0 <= resultado["probability"] <= 1
    assert resultado["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert info["model_version"]
    assert info["run_id"]
