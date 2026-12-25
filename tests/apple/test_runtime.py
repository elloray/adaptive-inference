import os
from pathlib import Path
import subprocess
import sys


def test_backend_import_without_compiler_or_sdk():
    root = Path(__file__).resolve().parents[2]
    command = """
import sys
sys.path.insert(0,sys.argv[1])
from adaptive_apple.coreai import Graph, Runtime
from adaptive_apple.routing import Router
assert not set(sys.modules) & {'coreai', 'torch', 'numpy', '_adaptive_apple_coreai'}
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", command, root],
                   env={"PATH": os.defpath}, check=True, timeout=20)
