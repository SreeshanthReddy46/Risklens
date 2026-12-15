FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir pandas pyarrow httpx

COPY services/replayer/replay.py /app/replay.py

CMD ["python", "/app/replay.py", "--api-url", "http://api:8000", "--data-path", "/app/data/interim/test_raw.parquet", "--speed", "25.0", "--limit", "1000"]