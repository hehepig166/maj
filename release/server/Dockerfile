FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY src/pyproject.toml src/uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/maj ./maj
COPY src/data/policies ./data/policies
COPY src/data/scores ./data/scores
COPY src/scripts ./scripts
COPY src/configs ./configs
COPY record_table.py .
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "record_table.py"]
