FROM python:3.10-slim

# Install Java (required for Spark)
RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-11-jre-headless curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Set working directory
WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir \
    pyspark==3.5.0 \
    mlflow==2.9.0 \
    shap==0.44.0 \
    scikit-learn==1.3.2 \
    pandas==2.1.4 \
    numpy==1.26.2 \
    matplotlib==3.8.2 \
    seaborn==0.13.0 \
    jupyter==1.0.0 \
    nbconvert==7.12.0 \
    pytest==7.4.3 \
    psutil==5.9.6 \
    pyyaml==6.0.1

# Copy project structure
COPY notebooks/ notebooks/
COPY scripts/ scripts/
COPY config/ config/
COPY tests/ tests/
COPY data/schemas/ data/schemas/
COPY environment.yml .

# Make setup script executable
RUN chmod +x scripts/setup_environment.sh

# Create required directories
RUN mkdir -p data/census_parquet data/samples saved_models checkpoints logs dataset

# Expose Jupyter and MLflow ports
EXPOSE 8888 5000

# Default command: run full pipeline
CMD ["python", "scripts/run_pipeline.py"]
