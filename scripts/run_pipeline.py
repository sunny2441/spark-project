#!/usr/bin/env python3
"""
run_pipeline.py — End-to-end Census BigData ML Pipeline Runner
Runs everything in order:
  1. Unit & integration tests        (pytest)
  2. Data Ingestion notebook
  3. Feature Engineering notebook
  4. Model Training notebook
  5. Evaluation notebook
  6. Performance Profiler script
"""

import subprocess
import sys
import time
import os
import yaml


def load_spark_config(config_path="config/spark_config.yaml"):
    """Load Spark configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def run_notebook(notebook_path, step_name):
    """Execute a Jupyter notebook via the _run_notebook.py wrapper.

    The wrapper sets asyncio.WindowsSelectorEventLoopPolicy *before* importing
    nbconvert / ZMQ / tornado, which is the only reliable fix for the
    'Proactor event loop / Kernel didn't respond' error on Windows Python 3.10+.
    """
    print(f"\n{'='*60}")
    print(f"  STEP: {step_name}")
    print(f"  Notebook: {notebook_path}")
    print(f"{'='*60}")

    start = time.time()

    env = os.environ.copy()
    env["PYSPARK_PYTHON"] = sys.executable
    env["PYSPARK_DRIVER_PYTHON"] = sys.executable

    cmd = [
        sys.executable,
        "scripts/_run_notebook.py",
        notebook_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.time() - start

    if result.returncode != 0:
        # Print both stdout and stderr so the real error is visible
        output = (result.stdout + result.stderr).strip()
        print(f"  ERROR in {step_name}:\n{output[:2000]}")
        return False, elapsed
    else:
        print(f"  COMPLETED in {elapsed:.2f}s")
        if result.stdout.strip():
            print(result.stdout.strip())
        return True, elapsed


def run_tests(step_name="Unit & Integration Tests"):
    """Run pytest test suite."""
    print(f"\n{'='*60}")
    print(f"  STEP: {step_name}")
    print(f"  Command: pytest tests/test_pipeline.py -v")
    print(f"{'='*60}")

    start = time.time()

    cmd = [sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-v", "--tb=short"]
    result = subprocess.run(cmd, capture_output=False, text=True)  # stream output live
    elapsed = time.time() - start

    success = result.returncode == 0
    if success:
        print(f"\n  Tests PASSED in {elapsed:.2f}s")
    else:
        print(f"\n  Tests FAILED in {elapsed:.2f}s (continuing pipeline...)")
    return success, elapsed


def run_profiler(step_name="Performance Profiler"):
    """Run the performance profiler script."""
    print(f"\n{'='*60}")
    print(f"  STEP: {step_name}")
    print(f"  Script: scripts/performance_profiler.py")
    print(f"{'='*60}")

    start = time.time()

    cmd = [sys.executable, "scripts/performance_profiler.py"]
    result = subprocess.run(cmd, capture_output=False, text=True)  # stream output live
    elapsed = time.time() - start

    success = result.returncode == 0
    if success:
        print(f"\n  Profiler COMPLETED in {elapsed:.2f}s")
    else:
        print(f"\n  Profiler FAILED in {elapsed:.2f}s")
    return success, elapsed


def main():
    """Run the full pipeline: tests → notebooks → profiler."""
    print("=" * 60)
    print("  Census BigData ML Pipeline — Full Execution")
    print("=" * 60)

    pipeline_start = time.time()

    # Load configuration
    config = load_spark_config()
    print(f"  Spark config loaded: {config['spark']['app_name']}")
    print(f"  Master: {config['spark']['master']}")

    all_results = []

    # ── Step 1: Run tests ──────────────────────────────────────
    success, elapsed = run_tests()
    all_results.append(("Tests (pytest)", success, elapsed))
    # Tests failing does NOT abort the pipeline — just warns

    # ── Steps 2-5: Run notebooks in order ─────────────────────
    notebooks = [
        ("notebooks/1_data_ingestion.ipynb",      "Data Ingestion & Parquet Storage"),
        ("notebooks/2_feature_engineering.ipynb",  "Feature Engineering & EDA"),
        ("notebooks/3_model_training.ipynb",        "Model Training & MLflow Tracking"),
        ("notebooks/4_evaluation.ipynb",            "Evaluation & SHAP Explainability"),
    ]

    pipeline_ok = True
    for notebook_path, step_name in notebooks:
        if not os.path.exists(notebook_path):
            print(f"\n  WARNING: {notebook_path} not found. Skipping.")
            all_results.append((step_name, False, 0.0))
            continue

        success, elapsed = run_notebook(notebook_path, step_name)
        all_results.append((step_name, success, elapsed))

        if not success:
            print(f"\n  Pipeline FAILED at: {step_name}. Aborting remaining notebooks.")
            pipeline_ok = False
            break

    # ── Step 6: Performance Profiler ──────────────────────────
    # Only run profiler if notebooks completed successfully
    if pipeline_ok:
        if os.path.exists("scripts/performance_profiler.py"):
            success, elapsed = run_profiler()
            all_results.append(("Performance Profiler", success, elapsed))
        else:
            print("\n  WARNING: scripts/performance_profiler.py not found. Skipping.")
            all_results.append(("Performance Profiler", False, 0.0))
    else:
        all_results.append(("Performance Profiler", False, 0.0))
        print("\n  Skipping Performance Profiler due to earlier failure.")

    # ── Final Summary ──────────────────────────────────────────
    total_time = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"  Pipeline Summary")
    print(f"{'='*60}")
    for step_name, success, elapsed in all_results:
        status = "PASS" if success else "FAIL"
        time_str = f"{elapsed:.2f}s" if elapsed > 0 else "skipped"
        print(f"  [{status}]  {step_name:<45} {time_str}")
    print(f"\n  Total pipeline time: {total_time:.2f}s")
    print(f"{'='*60}")

    overall_ok = all(s for _, s, _ in all_results)
    if overall_ok:
        print("\n  All steps completed successfully!")
    else:
        failed = [n for n, s, _ in all_results if not s]
        print(f"\n  Failed steps: {', '.join(failed)}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
