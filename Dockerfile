
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/api.py src/api.py

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
