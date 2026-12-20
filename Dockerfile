FROM python:3.13-slim

WORKDIR /app
RUN addgroup --system sg && adduser --system --ingroup sg sg

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sensorguard ./sensorguard
COPY benchmarks ./benchmarks
RUN chown -R sg:sg /app

USER sg
EXPOSE 8000
CMD ["uvicorn", "sensorguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
