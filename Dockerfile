FROM python:3.11.4-slim

# ── System deps ──────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    curl git wget ca-certificates zstd\
    && rm -rf /var/lib/apt/lists/*

# ── Install Qdrant binary ─────────────────────────────────────
RUN wget -q https://github.com/qdrant/qdrant/releases/download/v1.16.2/qdrant-x86_64-unknown-linux-musl.tar.gz \
    && tar -xzf qdrant-x86_64-unknown-linux-musl.tar.gz \
    && mv qdrant /usr/local/bin/qdrant \
    && chmod +x /usr/local/bin/qdrant \
    && rm qdrant-x86_64-unknown-linux-musl.tar.gz

# ── Install Ollama ────────────────────────────────────────────
RUN curl -fsSL https://ollama.com/install.sh | OLLAMA_NO_SYSTEMD=1 sh

# ── Python deps ───────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Pull embedding model ──────────────────────────────────────
RUN ollama serve & sleep 5 && ollama pull qwen3-embedding:0.6b && pkill ollama || true

# ── Copy your code ────────────────────────────────────────────
COPY . .

# ── Supervisor config ─────────────────────────────────────────
COPY supervisord.conf /etc/supervisord.conf

# ── Only expose external ports ────────────────────────────────
EXPOSE 8000 8001

CMD ["supervisord", "-c", "/etc/supervisord.conf"]
