FROM python:3.12-slim

WORKDIR /workspace

# Install test dependencies
RUN pip install --no-cache-dir pytest==8.3.4

# Copy only the original source file
COPY formatting.py /workspace/formatting.py