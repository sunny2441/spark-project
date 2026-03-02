# Census Income Classification — Big Data Machine Learning Project

## Overview
Binary classification pipeline predicting whether personal income exceeds $50,000
using the US Census ACS 2024 1-Year PUMS dataset (~1.17 GB, 286 columns).

## Dataset
- **Source:** US Census Bureau — American Community Survey (ACS) 2024 1-Year PUMS
- **URL:** https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_pus.zip
- **File:** `dataset/dataset.csv` (~1.17 GB, 286 columns)
- **Records:** ~1.6 million person records
- **Features Used:** 21 (AGEP, SCHL, SEX, MAR, WKHP, COW, OCCP, JWMNP, HINS1-4, CIT, NATIVITY, RAC1P, DIS, REGION, STATE, DIVISION, MIG, MIL)
- **Target:** `PINCP > $50,000` → `label = 1.0`, else `label = 0.0`

## Project Structure

```
project/
├── notebooks/
│   ├── 1_data_ingestion.ipynb        # Spark setup, RDD, Parquet
│   ├── 2_feature_engineering.ipynb   # Cleaning, EDA, broadcast join, scaling
│   ├── 3_model_training.ipynb        # 4 MLlib models, CV tuning, MLflow
│   └── 4_evaluation.ipynb            # Metrics, SHAP, scalability analysis
├── scripts/
│   ├── setup_environment.sh          # Environment setup
│   ├── run_pipeline.py               # End-to-end pipeline runner
│   └── performance_profiler.py       # Scalability profiler
├── config/
│   └── spark_config.yaml             # Spark resource configuration
├── data/
│   ├── schemas/census_schema.json    # Feature schema definition
│   └── samples/                      # Small test samples
├── tests/
│   └── test_pipeline.py              # pytest test suite
├── dataset/
│   └── dataset.csv                   # ACS 2024 PUMS data (place here)
├── .gitignore
├── environment.yml                   # Conda environment
├── Dockerfile                        # Container definition
└── README.md
```

## Machine Learning Models (4 Algorithms)
| Model | Tuning |
|-------|--------|
| Logistic Regression | CrossValidator (9 param combos) |
| Random Forest Classifier | CrossValidator (4 param combos) |
| Gradient Boosted Trees (GBT) | Direct fit |
| Linear Support Vector Machine | Direct fit |

## Technical Highlights
- **PySpark MLlib** — distributed training on full 1.17 GB dataset
- **RDD-based parallelization** — Bronze-layer data ingestion
- **Parquet** — columnar storage with compression & predicate pushdown
- **Broadcast join** — state reference data merged without shuffle
- **CrossValidator** with `parallelism=4` for hyperparameter tuning
- **StandardScaler** — feature normalization
- **Checkpointing** — breaks deep DAG lineage
- **MLflow** — experiment tracking for all 4 models
- **SHAP** — explainability via scikit-learn surrogate model
- **Scikit-learn baseline** — single-node comparison on 10% sample
- **Strong + Weak scaling** — scalability analysis (50–400 partitions)

## Quick Start

### 1. Setup Environment
```bash
# Option A: Conda
conda env create -f environment.yml
conda activate census_bigdata_env

# Option B: pip
pip install pyspark==3.5.0 mlflow==2.9.0 shap==0.44.0 scikit-learn==1.3.2 \
            pandas numpy matplotlib seaborn jupyter nbconvert pytest psutil pyyaml
```

### 2. Place Dataset
```
Place psam_pusa.csv (renamed to dataset.csv) at:  dataset/dataset.csv
```

### 3. Run Full Pipeline
```bash
python scripts/run_pipeline.py
```

### 4. Run Notebooks Manually (Step-by-Step)
```bash
jupyter notebook
# Open and run in order:
# notebooks/1_data_ingestion.ipynb
# notebooks/2_feature_engineering.ipynb
# notebooks/3_model_training.ipynb
# notebooks/4_evaluation.ipynb
```

### 5. Run Tests
```bash
python -m pytest tests/test_pipeline.py -v
```

### 6. Run Performance Profiler
```bash
python scripts/performance_profiler.py
```

### 7. Docker
```bash
docker build -t census-bigdata .
# Mount your dataset before running:
docker run -v $(pwd)/dataset:/app/dataset census-bigdata
```

## Outputs
| File | Description |
|------|-------------|
| `data/census_parquet/` | Parquet-converted dataset |
| `saved_models/` | All 4 trained models serialized |
| `mlruns/` | MLflow experiment tracking data |
| `feature_importance.png` | RF feature importance chart |
| `shap_summary.png` | SHAP beeswarm summary plot |
| `scalability_analysis.png` | Partition scaling chart |
| `scalability_profile.png` | Strong + weak scaling charts (profiler) |

## Evaluation Metrics
All 4 models are evaluated on:
- **Accuracy**, **Precision**, **Recall**, **F1 Score**, **AUC-ROC**
- Training time comparison: PySpark (100% data) vs scikit-learn (10% sample)
- Scalability analysis: 50, 100, 200, 400 partitions

## Requirements
- Python 3.10
- Java 11 (required for PySpark)
- ~8 GB RAM recommended
- ~5 GB disk space for parquet, models, and checkpoints
