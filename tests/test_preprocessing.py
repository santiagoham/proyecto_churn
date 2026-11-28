import numpy as np

from src.training.train import separar_datos
from tests.datos_prueba import COLUMNAS_CLIENTE


# Para comprobar que el pipeline funciona con valores faltantes
def test_pipeline_maneja_valores_faltantes(pipeline_prueba, datos_entrenamiento):
    X = datos_entrenamiento[COLUMNAS_CLIENTE].head(5).copy()
    X.loc[X.index[0], "TotalCharges"] = np.nan
    
    predicciones = pipeline_prueba.predict(X)
    
    assert len(predicciones) == 5


# Para comprobar que el pipeline no falla con una categoría que no vio al entrenar
def test_pipeline_maneja_categoria_desconocida(pipeline_prueba, datos_entrenamiento):
    X = datos_entrenamiento[COLUMNAS_CLIENTE].head(3).copy()
    X["PaymentMethod"] = "Metodo nuevo"
    
    probabilidades = pipeline_prueba.predict_proba(X)
    
    assert probabilidades.shape == (3, 2)


# Para comprobar que las probabilidades de cada fila suman 1
def test_probabilidades_suman_uno(pipeline_prueba, datos_entrenamiento):
    X = datos_entrenamiento[COLUMNAS_CLIENTE].head(10)
    
    probabilidades = pipeline_prueba.predict_proba(X)
    
    assert np.allclose(probabilidades.sum(axis=1), 1)


# Para comprobar que la partición no mezcla entrenamiento, validación y prueba
def test_particion_sin_mezcla_entre_conjuntos(datos_entrenamiento):
    X_train, X_valid, X_test, y_train, y_valid, y_test = separar_datos(
        datos_entrenamiento
    )
    
    indices_train = set(X_train.index)
    indices_valid = set(X_valid.index)
    indices_test = set(X_test.index)
    
    assert not indices_train & indices_valid
    assert not indices_train & indices_test
    assert not indices_valid & indices_test
    assert len(indices_train | indices_valid | indices_test) == len(datos_entrenamiento)


# Para comprobar que la partición es reproducible y no usa el identificador
def test_particion_reproducible_y_sin_identificador(datos_entrenamiento):
    primera = separar_datos(datos_entrenamiento)
    segunda = separar_datos(datos_entrenamiento)
    
    assert list(primera[2].index) == list(segunda[2].index)
    assert "customerID" not in primera[0].columns
    assert "Churn" not in primera[0].columns
