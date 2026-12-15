FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the exact dependency versions used by the project.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

# Run as a non-root user. Override these build args on Linux when needed
# to match the owner of bind-mounted output directories.
ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd --gid "${APP_GID}" app \
    && useradd --uid "${APP_UID}" --gid app --create-home app \
    && mkdir -p /app/data /app/models /app/predictions \
    && chown -R app:app /app

COPY --chown=app:app src/ /app/src/

USER app

# Show the training CLI help when the image is started without an override.
CMD ["python", "-m", "fidibo_rating.train", "--help"]
