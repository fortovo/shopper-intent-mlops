FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
 && useradd --uid 10001 --create-home service \
 && mkdir -p logs && chown service:service logs
COPY api.py features.py monitoring.py dashboard.html example.json model.joblib ./
USER service
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --retries=12 CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=2)"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
