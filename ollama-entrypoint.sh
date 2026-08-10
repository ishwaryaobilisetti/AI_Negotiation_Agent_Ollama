#!/bin/sh
set -e

MODEL="${OLLAMA_MODEL:-llama3}"

echo "[entrypoint] Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

echo "[entrypoint] Waiting for Ollama to become ready..."
READY=0
i=0
while [ $i -lt 60 ]; do
    if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        READY=1
        break
    fi
    i=$((i + 1))
    sleep 1
done

if [ "$READY" -eq 1 ]; then
    echo "[entrypoint] Pulling model '$MODEL' (first run may take several minutes)..."
    ollama pull "$MODEL" || echo "[entrypoint] WARNING: failed to pull '$MODEL'; negotiation requests will fail until it is available."
else
    echo "[entrypoint] WARNING: Ollama did not become ready in time; continuing anyway."
fi

echo "[entrypoint] Ollama is ready. PID=$OLLAMA_PID"
wait "$OLLAMA_PID"
