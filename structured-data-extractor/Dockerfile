# Local container demo: docker compose up --build  ->  http://localhost:8501
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app
RUN pip install --no-cache-dir uv

# Install dependencies first for better layer caching
COPY pyproject.toml README.md ./
RUN uv pip install --system -r pyproject.toml

COPY src ./src
COPY samples ./samples
COPY .streamlit ./.streamlit
RUN mkdir -p dlq && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
