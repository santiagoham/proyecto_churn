import pandas as pd


# Para convertir los datos validados en un DataFrame de una fila
def a_dataframe(datos):
    return pd.DataFrame([datos.model_dump()])


# Para convertir una probabilidad en un nivel de riesgo
def calcular_nivel_riesgo(probabilidad, umbral_medio, umbral_alto):
    if probabilidad >= umbral_alto:
        return "HIGH"
    
    if probabilidad >= umbral_medio:
        return "MEDIUM"
    
    return "LOW"


# Para realizar la predicción con el pipeline completo
def predecir(modelo, datos_cliente, umbrales):
    prediccion = int(modelo.predict(datos_cliente)[0])
    
    if prediccion == 1:
        resultado = "CHURN"
    else:
        resultado = "NO_CHURN"
    
    clases = list(modelo.classes_)
    indice_positivo = clases.index(1)
    
    probabilidad = float(
        modelo.predict_proba(datos_cliente)[0][indice_positivo]
    )
    
    nivel_riesgo = calcular_nivel_riesgo(
        probabilidad, umbrales["medium"], umbrales["high"]
    )
    
    return {
        "prediction": resultado,
        "probability": round(probabilidad, 4),
        "risk_level": nivel_riesgo
    }
