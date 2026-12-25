"""Applications linked to the native library alone, without Python on the loader path."""
import asyncio
from dataclasses import replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

import pytest

api = pytest.importorskip("_adaptive_apple_coreai")
pytest.importorskip("coreai")

from adaptive_apple.benchmarks.basic import graph
from adaptive_apple.coreai import Runtime


@pytest.fixture(scope="module")
def clients(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    build = Path(api.__file__).parent
    out = tmp_path_factory.mktemp("clients")
    for name in ("standalone", "cache"):
        subprocess.run([
            os.environ.get("CXX", "clang++"), "-std=c++20", "-mmacosx-version-min=27.0",
            "-I", root / "adaptive_apple/coreai/csrc", "-I", build, root / f"tests/apple/test_coreai_proj/{name}.cpp",
            "-L", build, "-ladaptive_coreai", "-Wl,-rpath," + str(build), "-o", out / name,
        ], check=True, timeout=90)
    for image in (out / "standalone", out / "cache", build / "libadaptive_coreai.dylib"):
        deps = subprocess.check_output(["otool", "-L", image], text=True).splitlines()[1:]
        assert all("python" not in Path(line.split(" (")[0]).name.lower() for line in deps)
    return out


@pytest.fixture
def client_env(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(tmp_path / "assets"))
    return dict(PATH=str(empty), HOME=str(tmp_path), CFFIXED_USER_HOME=str(tmp_path),
                COREAI_JIT_CACHE_DIR=str(tmp_path / "assets"), TMPDIR=str(tmp_path),
                DYLD_PRINT_LIBRARIES="1", COREAI_JIT_DEVICE="gpu")


def run_client(exe, env, *args, error=None):
    child = subprocess.run([exe, *args], env=env, text=True, capture_output=True, timeout=60)
    if error is not None:
        assert child.returncode == 1 and error in child.stderr, child.stderr[-1600:]
    else:
        assert child.returncode == 0, child.stderr[-1600:]
    if env.get("DYLD_PRINT_LIBRARIES"):
        assert "libadaptive_coreai.dylib" in child.stderr
        for line in child.stderr.splitlines():
            if line.startswith("dyld"):
                assert not Path(line).name.lower().startswith(("python", "libpython"))
    return child.stdout


def test_standalone(clients, client_env):
    from .accumulator import build

    async def author():
        j = Runtime()
        add, _ = await j.compile_without_load(graph())
        if version("coreai-core") != "1.0.0":
            return [add]
        entries = {name: {"total": ["float32", 4]} for name in ("add", "subtract")}
        state, _ = await j.compile_without_load(replace(graph(), builder=build, entries=entries, weights={}))
        return [add, state]

    assets = asyncio.run(author())
    for _ in range(2):
        assert "standalone OK (gpu)" in run_client(clients / "standalone", client_env, *assets)
    (assets[0] / "model.aimodel/main.mlirb").write_bytes(b"invalid")
    run_client(clients / "standalone", client_env, *assets, error="corrupt Core AI asset")


def test_cpp_graph_cache(clients, client_env):
    """Only the producer knows the external author. Readers have an empty PATH."""
    client = clients / "cache"
    run_client(client, client_env, error="registered graph builder")
    author = Path(__file__).with_name("author.py")
    producer = dict(os.environ, COREAI_JIT_DEVICE="gpu")
    assert "(gpu), builds=1" in run_client(client, producer, author)
    assets = Path(client_env["COREAI_JIT_CACHE_DIR"])
    manifest, = assets.rglob("meta.json")
    data = json.loads(manifest.read_text())
    assert data["compiler_info"]["runtime"] == "CoreAI"
    assert data["config"] == {"extra_signature": "cache-test-v1"}
    assert data["compiler_options"] == {"bias": 2}
    assert data["key"] == manifest.parent.name
    for device in ("ane", "auto"):
        output = run_client(client, dict(client_env, COREAI_JIT_DEVICE=device))
        assert f"({device}), builds=0" in output
    (manifest.parent / "model.aimodel/main.mlirb").write_bytes(b"invalid")
    run_client(client, client_env, error="corrupt Core AI asset")
