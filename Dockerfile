FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KB_CORPUS_PATH=/app/data/corpus.json OPENBLAS_NUM_THREADS=1 PYTHONPATH=/app/src
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . && groupadd -r kb && useradd -r -g kb kb
COPY data ./data
COPY benchmark.py README.md ./
COPY reports ./reports
COPY tools ./tools
USER kb
EXPOSE 8000
CMD ["uvicorn", "enterprise_kb.api:app", "--host", "0.0.0.0", "--port", "8000"]
