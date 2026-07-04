FROM python:3.10-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY api.py .
COPY app.py .
COPY Index.html .
COPY saved_models/ ./saved_models/

# Hugging Face Spaces expects port 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]