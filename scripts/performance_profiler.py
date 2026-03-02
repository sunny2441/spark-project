#!/usr/bin/env python3
"""
performance_profiler.py — Spark Performance Profiler
Profiles execution time, memory, partitions, and scalability.
"""

import time
import psutil
import os
import sys
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession

# Fix for Windows: point Spark workers at the current Python executable
# to avoid "Python worker failed to connect back" errors.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
from pyspark.ml.feature import VectorAssembler
from pyspark.sql.functions import col, when


def get_system_metrics():
    """Capture current system resource usage."""
    return {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "memory_used_gb": psutil.virtual_memory().used / (1024**3),
        "memory_total_gb": psutil.virtual_memory().total / (1024**3),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_usage_percent": psutil.disk_usage('/').percent
    }


def profile_partitions(df, label="DataFrame"):
    """Profile partition count and row distribution."""
    num_partitions = df.rdd.getNumPartitions()
    row_count = df.count()
    avg_rows_per_partition = row_count / num_partitions if num_partitions > 0 else 0

    print(f"\n  [{label}] Partition Profile:")
    print(f"    Partitions:            {num_partitions}")
    print(f"    Total Rows:            {row_count:,}")
    print(f"    Avg Rows/Partition:    {avg_rows_per_partition:,.0f}")

    return {
        "label": label,
        "num_partitions": num_partitions,
        "row_count": row_count,
        "avg_rows_per_partition": avg_rows_per_partition
    }


def prepare_dataframe(spark):
    """Load and prepare the dataset from Parquet."""
    feature_cols = [
        "AGEP", "SCHL", "SEX", "MAR", "WKHP", "COW", "OCCP",
        "JWMNP", "HINS1", "HINS2", "HINS3", "HINS4", "CIT",
        "NATIVITY", "RAC1P", "DIS", "REGION", "STATE", "DIVISION",
        "MIG", "MIL"
    ]

    df = spark.read.parquet("data/census_parquet")
    available_feature_cols = [c for c in feature_cols if c in df.columns]

    selected = available_feature_cols + (["PINCP"] if "PINCP" in df.columns else [])
    df = df.select(selected)

    for c in selected:
        df = df.withColumn(c, col(c).cast("double"))

    if "PINCP" in df.columns:
        df = df.filter(col("PINCP").isNotNull())
        df = df.withColumn("label", when(col("PINCP") > 50000, 1.0).otherwise(0.0))
        df = df.drop("PINCP")

    for c in available_feature_cols:
        df = df.fillna({c: 0.0})

    return df, available_feature_cols


def strong_scaling_test(spark, df, feature_cols):
    """
    Strong Scaling: Fixed problem size, increasing parallelism (partitions).
    Measures execution time as resources scale up.
    """
    print("\n" + "="*60)
    print("  Strong Scaling Test")
    print("="*60)

    results = []
    for num_partitions in [50, 100, 200, 400]:
        df_scaled = df.repartition(num_partitions)
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features_temp",
            handleInvalid="skip"
        )

        start = time.time()
        df_temp = assembler.transform(df_scaled)
        df_temp.count()  # Force evaluation
        elapsed = time.time() - start

        metrics = get_system_metrics()
        results.append({
            "num_partitions": num_partitions,
            "execution_time_sec": elapsed,
            "cpu_percent": metrics["cpu_percent"],
            "memory_used_gb": metrics["memory_used_gb"]
        })
        print(f"  Partitions={num_partitions:>4}: {elapsed:.2f}s | CPU={metrics['cpu_percent']:>5.1f}% | RAM={metrics['memory_used_gb']:.1f}GB")

    return results


def weak_scaling_test(spark, df, feature_cols):
    """
    Weak Scaling: Problem size grows proportionally with resources.
    Measures if execution time stays constant as data + partitions scale.
    """
    print("\n" + "="*60)
    print("  Weak Scaling Test")
    print("="*60)

    results = []

    for fraction, num_partitions in [(0.25, 50), (0.5, 100), (0.75, 150), (1.0, 200)]:
        df_sample = df.sample(fraction=fraction, seed=42).repartition(num_partitions)
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features_temp",
            handleInvalid="skip"
        )

        start = time.time()
        df_temp = assembler.transform(df_sample)
        count = df_temp.count()
        elapsed = time.time() - start

        results.append({
            "fraction": fraction,
            "num_rows": count,
            "num_partitions": num_partitions,
            "execution_time_sec": elapsed
        })
        print(f"  Fraction={fraction:.0%}, Partitions={num_partitions}: {elapsed:.2f}s ({count:,} rows)")

    return results


def plot_results(strong_results, weak_results):
    """Plot scaling results and save charts."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Strong scaling
    partitions = [r["num_partitions"] for r in strong_results]
    times_strong = [r["execution_time_sec"] for r in strong_results]
    axes[0].plot(partitions, times_strong, marker='o', linewidth=2, color='steelblue')
    axes[0].set_xlabel("Number of Partitions")
    axes[0].set_ylabel("Execution Time (s)")
    axes[0].set_title("Strong Scaling")
    axes[0].grid(True)

    # Weak scaling
    fractions = [r["fraction"] for r in weak_results]
    times_weak = [r["execution_time_sec"] for r in weak_results]
    axes[1].plot([f"{int(f*100)}%" for f in fractions], times_weak, marker='s', linewidth=2, color='darkorange')
    axes[1].set_xlabel("Data Fraction")
    axes[1].set_ylabel("Execution Time (s)")
    axes[1].set_title("Weak Scaling")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("scalability_profile.png", dpi=100)
    print("\n  Scalability charts saved to scalability_profile.png")


def main():
    """Run full performance profiling."""
    spark = SparkSession.builder \
        .appName("Census_Performance_Profiler") \
        .getOrCreate()

    print("="*60)
    print("  Census BigData ML — Performance Profiler")
    print("="*60)

    # System baseline
    print("\n  System Baseline:")
    baseline = get_system_metrics()
    for k, v in baseline.items():
        print(f"    {k}: {v}")

    # Load and prepare data
    df, feature_cols = prepare_dataframe(spark)

    # Partition profiling
    profile_partitions(df, "Prepared Dataset")

    # Strong scaling
    strong_results = strong_scaling_test(spark, df, feature_cols)

    # Weak scaling
    weak_results = weak_scaling_test(spark, df, feature_cols)

    # Plot charts
    plot_results(strong_results, weak_results)

    # Print summary
    print("\n" + "="*60)
    print("  Profiling Summary")
    print("="*60)
    print("\n  Strong Scaling:")
    for r in strong_results:
        print(f"    {r['num_partitions']:>4} partitions -> {r['execution_time_sec']:.2f}s")
    print("\n  Weak Scaling:")
    for r in weak_results:
        print(f"    {int(r['fraction']*100):>3}% data, {r['num_partitions']:>3} partitions -> {r['execution_time_sec']:.2f}s ({r['num_rows']:,} rows)")

    print("\n  Profiling complete.")
    spark.stop()


if __name__ == "__main__":
    main()
