FROM python:3.11-slim

WORKDIR /opt/program

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

ENV PYTHONPATH=/opt/program/src
ENV PYTHONUNBUFFERED=1
ENV SAGEMAKER_BIND_TO_PORT=8080

EXPOSE 8080

ENTRYPOINT ["python", "/opt/program/src/serve.py"]
