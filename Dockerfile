FROM python:3.11-slim

WORKDIR /app

# build-essential is needed for some sentence-transformers/torch wheels on certain platforms
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "chat.py"]
