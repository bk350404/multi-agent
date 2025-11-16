# Multi-stage Dockerfile for Multi-Agent System

# Build stage
FROM python:3.11-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create and set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt requirements-dev.txt ./

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy source code
COPY . .

# Install the package
RUN pip install -e .

# Production stage
FROM python:3.11-slim as production

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MAS_ENVIRONMENT=production

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    gnupg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Docker CLI (for container operations)
RUN curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/debian bullseye stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null && \
    apt-get update && \
    apt-get install -y docker-ce-cli && \
    rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r masuser && useradd -r -g masuser masuser

# Create application directories
RUN mkdir -p /app/data/logs /app/data/vectors /app/data/models /app/workspace && \
    chown -R masuser:masuser /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY --chown=masuser:masuser . /app

# Set working directory
WORKDIR /app

# Switch to non-root user
USER masuser

# Expose ports
EXPOSE 8000 9090 3000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python scripts/maintenance/health_check.py || exit 1

# Default command
CMD ["python", "src/main.py"]

# Development stage
FROM builder as development

# Install development dependencies
RUN pip install -r requirements-dev.txt

# Install additional development tools
RUN apt-get update && apt-get install -y \
    vim \
    htop \
    tree \
    && rm -rf /var/lib/apt/lists/*

# Set development environment
ENV MAS_ENVIRONMENT=development \
    PYTHONPATH=/app/src

# Expose additional ports for development
EXPOSE 8000 9090 3000 5555 8080

# Development command with auto-reload
CMD ["python", "-m", "uvicorn", "api.rest.app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Testing stage
FROM development as testing

# Copy test files
COPY tests/ /app/tests/

# Set test environment
ENV MAS_ENVIRONMENT=testing

# Run tests
CMD ["python", "-m", "pytest", "tests/", "-v", "--cov=src", "--cov-report=html"]

# Production-minimal stage (smaller image)
FROM python:3.11-alpine as production-minimal

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MAS_ENVIRONMENT=production

# Install runtime dependencies
RUN apk add --no-cache \
    curl \
    ca-certificates \
    gcc \
    musl-dev \
    libffi-dev

# Create non-root user
RUN addgroup -S masuser && adduser -S masuser -G masuser

# Create application directories
RUN mkdir -p /app/data/logs /app/data/vectors /app/data/models /app/workspace && \
    chown -R masuser:masuser /app

# Copy requirements and install dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY --chown=masuser:masuser src/ /app/src/
COPY --chown=masuser:masuser config/ /app/config/
COPY --chown=masuser:masuser scripts/ /app/scripts/

# Set working directory
WORKDIR /app

# Switch to non-root user
USER masuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python scripts/maintenance/health_check.py || exit 1

# Default command
CMD ["python", "src/main.py"]