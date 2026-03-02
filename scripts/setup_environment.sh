#!/bin/bash
# setup_environment.sh — Environment setup for Census BigData ML Pipeline

echo "============================================"
echo "  Census BigData ML Pipeline — Environment Setup"
echo "============================================"

# 1. Create and activate conda environment
conda env create -f environment.yml
conda activate census_bigdata_env

# 2. Verify Java (required for Spark)
java -version
if [ $? -ne 0 ]; then
    echo "ERROR: Java not found. Install JDK 8 or 11."
    exit 1
fi

# 3. Verify Spark installation
spark-submit --version
if [ $? -ne 0 ]; then
    echo "WARNING: spark-submit not found. PySpark will use bundled Spark via pyspark."
fi

# 4. Install Python packages
pip install pyspark==3.5.0 mlflow==2.9.0 shap==0.44.0 scikit-learn==1.3.2 pandas numpy matplotlib seaborn

# 5. Create required directories
mkdir -p data/census_parquet
mkdir -p data/schemas
mkdir -p data/samples
mkdir -p saved_models
mkdir -p checkpoints
mkdir -p logs

echo "============================================"
echo "  Setup complete. Run: python scripts/run_pipeline.py"
echo "============================================"
