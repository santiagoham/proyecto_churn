import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Para definir las rutas y la semilla (la misma que se usó para entrenar)
RUTA_DATOS = "data/raw/customer_churn_historical.csv"
RUTA_REPORTE = "monitoring/drift_report.html"
RUTA_RESUMEN = "monitoring/drift_summary.json"
SEMILLA = 42

# Para definir el tipo de cada variable
COLUMNAS_NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Para definir los cambios que se simulan en el lote de producción
FACTOR_TENURE = 0.6
FACTOR_CARGO_MENSUAL = 1.15
PROPORCION_CONTRATO_MENSUAL = 0.25
PROPORCION_CHEQUE_ELECTRONICO = 0.20


# Para cargar los datos y separar las variables que usa el modelo
def cargar_variables(ruta):
    df = pd.read_csv(ruta)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    
    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"].map({"Yes": 1, "No": 0})
    
    return X, y


# Para obtener los datos de referencia (con los que se entrenó el modelo final)
# y los datos de prueba, que el modelo nunca vio
def separar_referencia_y_prueba(X, y):
    X_referencia, X_prueba, _, _ = train_test_split(
        X, y,
        test_size=0.2,
        random_state=SEMILLA,
        stratify=y
    )
    
    return X_referencia, X_prueba


# Para simular un lote de producción con cambios controlados en algunas variables
def simular_lote_produccion(X_prueba):
    generador = np.random.RandomState(SEMILLA)
    lote = X_prueba.copy()
    
    # Clientes más nuevos: baja la antigüedad
    lote["tenure"] = (lote["tenure"] * FACTOR_TENURE).round().astype(int)
    
    # Aumento de precios: sube el cargo mensual
    lote["MonthlyCharges"] = (
        lote["MonthlyCharges"] * FACTOR_CARGO_MENSUAL
    ).round(2)
    
    # El total acumulado se recalcula con los nuevos valores
    lote["TotalCharges"] = (
        lote["tenure"] * lote["MonthlyCharges"]
    ).where(lote["TotalCharges"].notna())
    
    # Más clientes con contrato mes a mes
    otros_contratos = lote["Contract"] != "Month-to-month"
    cambian = otros_contratos & (
        generador.rand(len(lote)) < PROPORCION_CONTRATO_MENSUAL
    )
    lote.loc[cambian, "Contract"] = "Month-to-month"
    
    # Más clientes que pagan con cheque electrónico
    otros_pagos = lote["PaymentMethod"] != "Electronic check"
    cambian = otros_pagos & (
        generador.rand(len(lote)) < PROPORCION_CHEQUE_ELECTRONICO
    )
    lote.loc[cambian, "PaymentMethod"] = "Electronic check"
    
    return lote


# Para generar el reporte de Data Drift con Evidently
def generar_reporte(referencia, actual):
    categoricas = [
        columna for columna in referencia.columns
        if columna not in COLUMNAS_NUMERICAS
    ]
    
    mapeo = ColumnMapping(
        numerical_features=COLUMNAS_NUMERICAS,
        categorical_features=categoricas
    )
    
    reporte = Report(metrics=[DataDriftPreset()])
    reporte.run(
        reference_data=referencia,
        current_data=actual,
        column_mapping=mapeo
    )
    
    return reporte


# Para resumir los resultados del reporte
def resumir_reporte(reporte):
    resultado = reporte.as_dict()["metrics"]
    general = resultado[0]["result"]
    por_columna = resultado[1]["result"]["drift_by_columns"]
    
    columnas = []
    
    for nombre, datos in por_columna.items():
        columnas.append({
            "columna": nombre,
            "tipo": datos["column_type"],
            "test_estadistico": datos["stattest_name"],
            "puntaje": round(float(datos["drift_score"]), 4),
            "umbral": datos["stattest_threshold"],
            "drift": bool(datos["drift_detected"])
        })
    
    return {
        "columnas_analizadas": general["number_of_columns"],
        "columnas_con_drift": general["number_of_drifted_columns"],
        "proporcion_con_drift": round(float(general["share_of_drifted_columns"]), 4),
        "drift_en_el_dataset": bool(general["dataset_drift"]),
        "columnas": columnas
    }


def main():
    X, y = cargar_variables(RUTA_DATOS)
    referencia, prueba = separar_referencia_y_prueba(X, y)
    actual = simular_lote_produccion(prueba)
    
    print(f"Filas de referencia: {len(referencia)}")
    print(f"Filas del lote simulado: {len(actual)}")
    
    reporte = generar_reporte(referencia, actual)
    
    Path("monitoring").mkdir(exist_ok=True)
    reporte.save_html(RUTA_REPORTE)
    
    resumen = resumir_reporte(reporte)
    resumen["simulacion"] = {
        "semilla": SEMILLA,
        "factor_tenure": FACTOR_TENURE,
        "factor_cargo_mensual": FACTOR_CARGO_MENSUAL,
        "proporcion_contrato_mensual": PROPORCION_CONTRATO_MENSUAL,
        "proporcion_cheque_electronico": PROPORCION_CHEQUE_ELECTRONICO
    }
    
    with open(RUTA_RESUMEN, "w") as archivo:
        json.dump(resumen, archivo, indent=4)
    
    print(
        f"\nColumnas con drift: {resumen['columnas_con_drift']} "
        f"de {resumen['columnas_analizadas']}"
    )
    print(f"Drift en el dataset: {resumen['drift_en_el_dataset']}")
    print("\nDetalle por columna (ordenado por puntaje):")
    
    tabla = pd.DataFrame(resumen["columnas"]).sort_values("puntaje")
    print(tabla[["columna", "test_estadistico", "puntaje", "drift"]].to_string(index=False))
    
    print(f"\nReporte guardado en {RUTA_REPORTE}")


if __name__ == "__main__":
    main()
