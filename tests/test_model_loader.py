import json

import pytest

from app.model_loader import ErrorCargaModelo, cargar_modelo


# Para comprobar que el modelo y su información se cargan correctamente
def test_carga_modelo_correctamente(archivos_modelo):
    ruta_modelo, ruta_info, info_esperada = archivos_modelo
    
    modelo, info = cargar_modelo(ruta_modelo, ruta_info)
    
    assert hasattr(modelo, "predict")
    assert hasattr(modelo, "predict_proba")
    assert info["model_version"] == info_esperada["model_version"]
    assert info["run_id"] == info_esperada["run_id"]


# Para comprobar que falla si no existe el modelo
def test_error_si_no_existe_el_modelo(archivos_modelo, tmp_path):
    _, ruta_info, _ = archivos_modelo
    
    with pytest.raises(ErrorCargaModelo):
        cargar_modelo(tmp_path / "no_existe.joblib", ruta_info)


# Para comprobar que falla si no existe la información del modelo
def test_error_si_no_existe_la_informacion(archivos_modelo, tmp_path):
    ruta_modelo, _, _ = archivos_modelo
    
    with pytest.raises(ErrorCargaModelo):
        cargar_modelo(ruta_modelo, tmp_path / "no_existe.json")


# Para comprobar que falla si el modelo no coincide con su hash registrado
def test_error_si_el_hash_no_coincide(archivos_modelo, tmp_path):
    ruta_modelo, _, info = archivos_modelo
    info_modificada = {**info, "model_sha256": "hash-incorrecto"}
    ruta_info = tmp_path / "model_info.json"
    ruta_info.write_text(json.dumps(info_modificada))
    
    with pytest.raises(ErrorCargaModelo, match="no coincide"):
        cargar_modelo(ruta_modelo, ruta_info)


# Para comprobar que falla si la información está incompleta
def test_error_si_falta_un_campo_en_la_informacion(archivos_modelo, tmp_path):
    ruta_modelo, _, info = archivos_modelo
    info_incompleta = {k: v for k, v in info.items() if k != "run_id"}
    ruta_info = tmp_path / "model_info.json"
    ruta_info.write_text(json.dumps(info_incompleta))
    
    with pytest.raises(ErrorCargaModelo, match="run_id"):
        cargar_modelo(ruta_modelo, ruta_info)


# Para comprobar que falla si los umbrales de riesgo no son válidos
def test_error_si_los_umbrales_no_son_validos(archivos_modelo, tmp_path):
    ruta_modelo, _, info = archivos_modelo
    info_invalida = {**info, "thresholds": {"medium": 0.8, "high": 0.4}}
    ruta_info = tmp_path / "model_info.json"
    ruta_info.write_text(json.dumps(info_invalida))
    
    with pytest.raises(ErrorCargaModelo, match="umbrales"):
        cargar_modelo(ruta_modelo, ruta_info)
