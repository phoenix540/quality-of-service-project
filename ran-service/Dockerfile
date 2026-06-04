FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.3.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY api.py .

ENV RAN_PROJECT_PATH=/ran_project
ENV RAN_INFERENCE_INTERVAL=30

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8003"]
