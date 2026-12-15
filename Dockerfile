# Official lightweight Python image
FROM python:3.12-slim

# Python runtime configuration
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PIP_DISABLE_PIP_VERSION_CHECK=1

# Application working directory
WORKDIR /app

# Install dependencies first for better Docker layer caching
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY src/ ./src/

# Include project datasets
COPY data/ ./data/

# Create directories for generated artifacts
RUN mkdir -p /app/models /app/predictions

# Default working directory
WORKDIR /app
