"""
_run_notebook.py — Notebook execution wrapper.

Sets asyncio.WindowsSelectorEventLoopPolicy BEFORE nbconvert/ZMQ/tornado
are imported, which is the only reliable way to avoid:
  "Proactor event loop does not implement add_reader"
  "Kernel didn't respond in 60 seconds"
on Windows Python 3.10+.

Usage:
    python scripts/_run_notebook.py <notebook_path>
"""

import sys
import asyncio

# ── Must happen before ANY zmq / tornado / jupyter import ──────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# ── Now safe to import nbconvert ────────────────────────────────────────────
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

def run(notebook_path: str, timeout: int = 7200):
    print(f"[runner] Executing: {notebook_path}")

    with open(notebook_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(
        timeout=timeout,
        kernel_name="python3",
    )

    # Execute relative to the project root (where run_pipeline.py is called from)
    ep.preprocess(nb, {"metadata": {"path": os.getcwd()}})

    # Write the executed notebook back (same behaviour as nbconvert --execute)
    out_path = notebook_path.replace(".ipynb", ".nbconvert.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"[runner] Done. Output: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/_run_notebook.py <notebook_path>")
        sys.exit(1)
    run(sys.argv[1])
