FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RUN=/app/state/run \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false OMP_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 analyst \
    && install -d -o analyst -g analyst /app/state /app/data
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY *.py example.json ./
USER analyst
EXPOSE 8000 8501
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
