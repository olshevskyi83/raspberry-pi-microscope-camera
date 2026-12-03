FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
ENV PORT=3013
ENV MOCK_MODE=true
EXPOSE 3013
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "3013", "--workers", "1"]
