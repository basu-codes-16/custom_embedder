# Dockerfile — Custom Embedder Pipeline
# Build:  docker build -t custom-embedder .
# Run:    docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs custom-embedder

FROM python:3.11-slim

# System dependencies for pdfminer and matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpoppler-cpp-dev \
        pkg-config \
        fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer-cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK tokenizer data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Copy source files
COPY preprocessing.py embedder.py baseline.py clustering.py evaluation.py main.py ./

# data/ and outputs/ are expected to be mounted as volumes at runtime.
# Provide stub directories so the image works even without mounts.
RUN mkdir -p data outputs models

# Default command — override flags via `docker run ... custom-embedder --n_clusters 2`
ENTRYPOINT ["python", "main.py"]
CMD ["--data_dir", "data", "--output_dir", "outputs", "--n_clusters", "3"]
