FROM python:3.11-slim

WORKDIR /srv/lab10

COPY requirements-service.txt .
RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-service.txt

COPY config.yaml .
COPY model ./model
COPY src/app ./src/app

ENV PYTHONPATH=/srv/lab10/src
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
