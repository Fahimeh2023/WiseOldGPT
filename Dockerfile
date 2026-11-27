# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile for WiseOldGPT Multi-Agent API
# ─────────────────────────────────────────────────────────────────────────────
#
# MULTI-STAGE BUILD:
# Stage 1 (builder): Install all Python packages
# Stage 2 (runner): Copy only what's needed, discard build tools
# Result: Smaller final image (~300MB vs ~800MB)
#
# WHY python:3.11-slim?
# - slim: no apt packages pre-installed (smaller image)
# - 3.11: best performance for I/O-heavy async Python code
#
# BEST PRACTICES DEMONSTRATED:
# - Non-root user for security (don't run as root)
# - .dockerignore prevents copying unnecessary files
# - PYTHONDONTWRITEBYTECODE: no .pyc files (smaller image)
# - PYTHONUNBUFFERED: logs print immediately (not buffered)
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Build ─────────────────────────────────────────────────────────
FROM python:3.11-slim as builder

WORKDIR /build

# Install only build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a separate directory
# This makes copying to the final stage easier
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Run ───────────────────────────────────────────────────────────
FROM python:3.11-slim as runner

# Security: run as non-root user
RUN groupadd -r wisegpt && useradd -r -g wisegpt wisegpt

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Create directories that need to exist
RUN mkdir -p /app/chroma_db /app/profiles /app/emotion_model_adapted \
    && chown -R wisegpt:wisegpt /app

# Switch to non-root user
USER wisegpt

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Expose API port
EXPOSE 8000

# Start the application
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
