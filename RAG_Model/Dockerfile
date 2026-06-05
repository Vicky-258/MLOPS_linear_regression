FROM python:3.12-slim

# Install system dependencies for PDF parsing (pdftotext is in poppler-utils)
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install required numerical python libraries
RUN pip install --no-cache-dir numpy scipy pydantic

# Create uploads and log directory
RUN mkdir -p uploads mlruns

# Copy application source code
COPY embeddings.py vector_db.py generator.py rag_engine.py logger.py server.py ./
COPY static ./static

# Expose the API server port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Command to execute the server
CMD ["python", "server.py", "8000"]
