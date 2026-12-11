FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONUNBUFFERED=1 DASHBOARD_HOST=0.0.0.0 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project && uv cache clean
COPY *.py dashboard.html dataset.feather train.ipynb ./
COPY example/ ./artifacts/
EXPOSE 8765
CMD ["python", "dashboard.py"]
