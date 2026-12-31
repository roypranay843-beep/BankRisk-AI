FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY *.py ./
COPY example.json ./
RUN useradd -m analyst && chown analyst /app
USER analyst
COPY run ./run
EXPOSE 8000 8501
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
