FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.3.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY train_model.py .
COPY train_anomaly_model.py .
COPY train_congestion_model.py .
COPY train_lstm.py .

# Copy pre-trained model files (train once locally, never retrain on build)
COPY buffer_qos_model.pkl .
COPY anomaly_model.pkl .
COPY congestion_model.pkl .
COPY rtt_lstm.pt .

COPY app.py .
COPY ui.py .
COPY incident_service.py .
COPY templates ./templates

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]