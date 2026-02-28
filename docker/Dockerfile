FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for PDF parsing (PyMuPDF, pdfplumber)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY config/ config/
COPY evaluation/ evaluation/

# Create data directories
RUN mkdir -p data/{raw/{bis,bafin,kfw,eba_psd2},processed,chroma_db,bm25_index} logs

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
