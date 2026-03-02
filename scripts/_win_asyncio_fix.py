# _win_asyncio_fix.py — loaded via PYTHONSTARTUP before the kernel starts
# Fixes "Proactor event loop does not implement add_reader" warning and
# "no running event loop" RuntimeError when running Jupyter on Windows
# with Python 3.10+.
import sys
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
