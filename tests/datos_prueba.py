import numpy as np
import pandas as pd


# Para definir las columnas que utiliza el modelo y la variable objetivo
COLUMNAS_CLIENTE = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]


# Para crear datos de prueba con las mismas columnas que el dataset real
def crear_datos_prueba(cantidad=300, semilla=0):
    generador = np.random.default_rng(semilla)
    
    contrato = generador.choice(
        ["Month-to-month", "One year", "Two year"], cantidad
    )
    permanencia = generador.integers(0, 73, cantidad)
    cargo_mensual = generador.uniform(20, 110, cantidad).round(2)
    
    probabilidad = np.where(contrato == "Month-to-month", 0.5, 0.1)
    probabilidad = np.where(permanencia < 12, probabilidad + 0.2, probabilidad)
    abandono = generador.random(cantidad) < probabilidad
    
    df = pd.DataFrame({
        "customerID": [f"ID-{i}" for i in range(cantidad)],
        "gender": generador.choice(["Female", "Male"], cantidad),
        "SeniorCitizen": generador.integers(0, 2, cantidad),
        "Partner": generador.choice(["Yes", "No"], cantidad),
        "Dependents": generador.choice(["Yes", "No"], cantidad),
        "tenure": permanencia,
        "PhoneService": generador.choice(["Yes", "No"], cantidad),
        "MultipleLines": generador.choice(
            ["Yes", "No", "No phone service"], cantidad
        ),
        "InternetService": generador.choice(
            ["DSL", "Fiber optic", "No"], cantidad
        ),
        "OnlineSecurity": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "OnlineBackup": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "DeviceProtection": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "TechSupport": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "StreamingTV": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "StreamingMovies": generador.choice(
            ["Yes", "No", "No internet service"], cantidad
        ),
        "Contract": contrato,
        "PaperlessBilling": generador.choice(["Yes", "No"], cantidad),
        "PaymentMethod": generador.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            cantidad
        ),
        "MonthlyCharges": cargo_mensual,
        "TotalCharges": (permanencia * cargo_mensual).astype(float),
        "Churn": np.where(abandono, "Yes", "No")
    })
    
    # Para simular valores faltantes en TotalCharges
    df.loc[[3, 17, 42], "TotalCharges"] = np.nan
    
    return df
