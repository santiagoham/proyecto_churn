# Imagen base con Python (misma versión que se usó para entrenar)
FROM python:3.13-slim

# Para que los logs se vean en tiempo real
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /code

# Primero se instalan las dependencias de la API
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Después se copian el código de la API y el modelo entrenado
COPY app ./app
COPY models ./models

# La API no corre como administrador
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Arranque de la API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]