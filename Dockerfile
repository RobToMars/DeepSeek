# Offizielles Python-Image als Basis
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 11434

ENV OLLAMA_ADDRESS=0.0.0.0
ENV OLLAMA_PORT=11434

CMD ["python", "fake_ollama_server.py"]