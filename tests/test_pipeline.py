#!/usr/bin/env python3
"""
test_pipeline.py — Unit and integration tests for the Census BigData ML Pipeline.
Run with: python -m pytest tests/test_pipeline.py -v
"""

import pytest
import os
import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# Fix for Windows: Spark workers must use the same Python executable as the driver.
# Without this, PySpark searches for "python" which hits the Windows Store alias
# and causes "Python worker failed to connect back" errors.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


@pytest.fixture(scope="session")
def spark():
    """Create a SparkSession for testing."""
    spark = SparkSession.builder \
        .appName("Census_Pipeline_Tests") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "4") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    yield spark
    spark.stop()


@pytest.fixture(scope="session")
def sample_df(spark):
    """Load a sample of the dataset for testing."""
    df = spark.read.csv("dataset/dataset.csv", header=True, inferSchema=True)
    return df.limit(1000)


class TestDataIngestion:
    """Tests for data ingestion stage."""

    def test_csv_file_exists(self):
        assert os.path.exists("dataset/dataset.csv"), "Dataset CSV file not found at dataset/dataset.csv"

    def test_csv_file_size(self):
        size_gb = os.path.getsize("dataset/dataset.csv") / (1024**3)
        assert size_gb >= 0.001, f"Dataset too small: {size_gb:.4f} GB"

    def test_dataframe_columns(self, sample_df):
        assert len(sample_df.columns) > 10, f"Expected >10 columns, got {len(sample_df.columns)}"

    def test_dataframe_row_count(self, sample_df):
        count = sample_df.count()
        assert count > 0, "DataFrame is empty"


class TestFeatureEngineering:
    """Tests for feature engineering stage."""

    def test_selected_features_exist(self, sample_df):
        required = ["AGEP", "SCHL", "SEX", "MAR", "WKHP", "PINCP"]
        missing = [c for c in required if c not in sample_df.columns]
        assert len(missing) == 0, f"Missing columns: {missing}"

    def test_label_creation(self, spark, sample_df):
        from pyspark.sql.functions import col, when
        df = sample_df.withColumn("label", when(col("PINCP") > 50000, 1.0).otherwise(0.0))
        labels = {row.label for row in df.select("label").distinct().collect()}
        assert len(labels) >= 1, "Label column not created properly"

    def test_vector_assembler(self, sample_df):
        from pyspark.sql.functions import col
        df = sample_df.select("AGEP", "SEX").na.fill(0)
        for c in ["AGEP", "SEX"]:
            df = df.withColumn(c, col(c).cast("double"))
        assembler = VectorAssembler(inputCols=["AGEP", "SEX"], outputCol="features", handleInvalid="skip")
        result = assembler.transform(df)
        assert "features" in result.columns, "VectorAssembler failed to create features column"

    def test_standard_scaler(self, spark):
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (Vectors.dense([1.0, 2.0]),),
            (Vectors.dense([3.0, 4.0]),),
            (Vectors.dense([5.0, 6.0]),),
        ], ["features"])
        scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withStd=True, withMean=True)
        model = scaler.fit(data)
        result = model.transform(data)
        assert "scaledFeatures" in result.columns, "StandardScaler failed"

    def test_null_drop(self, spark, sample_df):
        from pyspark.sql.functions import col
        df = sample_df.withColumn("PINCP", col("PINCP").cast("double"))
        df_filtered = df.filter(col("PINCP").isNotNull())
        assert df_filtered.count() <= sample_df.count(), "Null drop increased row count"


class TestModelTraining:
    """Tests for model training stage."""

    def test_logistic_regression_runs(self, spark):
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (1.0, Vectors.dense([1.0, 2.0, 3.0])),
            (0.0, Vectors.dense([4.0, 5.0, 6.0])),
            (1.0, Vectors.dense([7.0, 8.0, 9.0])),
            (0.0, Vectors.dense([10.0, 11.0, 12.0])),
        ], ["label", "features"])
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
        model = lr.fit(data)
        assert model is not None, "Logistic Regression training failed"

    def test_random_forest_runs(self, spark):
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (1.0, Vectors.dense([1.0, 2.0])),
            (0.0, Vectors.dense([3.0, 4.0])),
            (1.0, Vectors.dense([5.0, 6.0])),
            (0.0, Vectors.dense([7.0, 8.0])),
        ], ["label", "features"])
        rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=10)
        model = rf.fit(data)
        assert model is not None, "Random Forest training failed"

    def test_train_test_split(self, spark):
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (float(i % 2), Vectors.dense([float(i), float(i+1)])) for i in range(100)
        ], ["label", "features"])
        train, test = data.randomSplit([0.8, 0.2], seed=42)
        train_count = train.count()
        test_count = test.count()
        total = train_count + test_count
        assert abs(total - 100) == 0, "Train/test split changed row count"
        assert 60 <= train_count <= 90, f"Unexpected train size: {train_count}"

    def test_cross_validator_builds(self, spark):
        from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
        from pyspark.ml.evaluation import BinaryClassificationEvaluator
        lr = LogisticRegression(maxIter=5)
        paramGrid = ParamGridBuilder().addGrid(lr.regParam, [0.1, 0.01]).build()
        evaluator = BinaryClassificationEvaluator(labelCol="label")
        cv = CrossValidator(estimator=lr, estimatorParamMaps=paramGrid, evaluator=evaluator, numFolds=2)
        assert cv is not None, "CrossValidator failed to build"


class TestEvaluation:
    """Tests for model evaluation stage."""

    def test_evaluator_runs(self, spark):
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (1.0, 1.0, Vectors.dense([0.1, 0.9])),
            (0.0, 0.0, Vectors.dense([0.8, 0.2])),
            (1.0, 1.0, Vectors.dense([0.3, 0.7])),
            (0.0, 1.0, Vectors.dense([0.4, 0.6])),
        ], ["label", "prediction", "rawPrediction"])
        evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction")
        auc = evaluator.evaluate(data)
        assert 0.0 <= auc <= 1.0, f"AUC out of range: {auc}"

    def test_multiclass_evaluator(self, spark):
        from pyspark.ml.evaluation import MulticlassClassificationEvaluator
        from pyspark.ml.linalg import Vectors
        data = spark.createDataFrame([
            (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0),
        ], ["label", "prediction"])
        evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
        accuracy = evaluator.evaluate(data, {evaluator.metricName: "accuracy"})
        assert 0.0 <= accuracy <= 1.0, f"Accuracy out of range: {accuracy}"


class TestOutputPaths:
    """Tests for expected output directories."""

    def test_output_dirs_creatable(self):
        dirs = ["data/census_parquet", "saved_models", "checkpoints", "logs"]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
            assert os.path.isdir(d), f"Failed to create directory: {d}"

    def test_config_file_exists(self):
        assert os.path.exists("config/spark_config.yaml"), "spark_config.yaml not found"

    def test_schema_file_exists(self):
        assert os.path.exists("data/schemas/census_schema.json"), "census_schema.json not found"
