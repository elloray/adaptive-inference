# Python graph authoring and Core AI bindings

Use `from adaptive_apple.coreai import Graph, Runtime`. Rebuild the extension
and native library together. Everything needed to compile them is in this
package, apart from the platform toolchain and the Python build dependencies.

## Installation

From a Python 3.12 environment on macOS 27 with the Swift Core AI SDK available,
run the following commands.

```sh
uv pip install '.[device,test]'
export USE_OS_COREAI=1
unset USE_LOCAL_COREAI
python -m adaptive_apple.coreai.build "$PWD/build/coreai"
export PYTHONPATH="$PWD/build/coreai"
export COREAI_JIT_CACHE_DIR="$PWD/build/cache"
python -m adaptive_apple.benchmarks.basic
```

The same build command works from an installed wheel with the device extra.
Keep the extension and the native library together. Choose the system
runtime before importing `coreai`. Use the [reproduction guide](../../docs/README.md)
for pinned versions and an isolated build and cache.

## Author, load and run

The [small graph](../benchmarks/basic.py) adds a constant bias. The first
line it prints gives an export directory and the cache source. Pass that
directory to the [standalone C++ client](../../tests/apple/test_coreai_proj/standalone.cpp) to run it without an interpreter.
Keep all files, including `.committed`, when moving a verified export.
The [client tests](../../tests/apple/test_coreai_proj/test_clients.py) also cover a
stateful model and check the dynamic libraries loaded by the process.

```python
import asyncio
import numpy as np
from adaptive_apple.coreai import Runtime
from adaptive_apple.benchmarks.basic import graph

async def run():
    runtime = Runtime(device="gpu", extra_signature="app-v1")
    g = graph().freeze()
    path, source = await runtime.compile_without_load(g)
    explicit = await runtime.load(path)
    kernel, source = await runtime.compile(g)
    x = np.arange(4, dtype=np.float32)
    for model in (explicit, kernel):
        result = await runtime.launch(model, {"x": x}, entry="main")
        np.testing.assert_array_equal(result["y"].numpy(), x + 1)
    runtime.close()

asyncio.run(run())
```

The Python builder receives a private specification, immutable weight views
and effective graph options. It returns an authoring Module or AIProgram.
The default `kernel.executor` is `native`. The async facade runs blocking calls
on worker threads, releasing the GIL for model loading and inference. NumPy
inputs are packed as needed. Use `runtime.make_state(kernel, entry)` for
zeroed mutable state and `runtime.bind(kernel, inputs)` for reusable inputs.
The native state allocator respects the specialized descriptor, including
interleaving and padding. A `runtime.tensor(array)` created from a host array
can have the correct logical shape and the wrong storage layout. `.numpy()`
materializes a copy. Descriptor requests report `bytes-fallback` when a packed
native copy is used.

For applications that own Python SDK NDArrays, use `COREAI_JIT_EXECUTOR=python`
before runtime construction. This explicit adapter retains SDK state, Metal
and IOSurface bindings and Python SDK error handling. It needs the Python
runtime on every call. The native executor never switches adapters on error.
Use `USE_OS_COREAI=1` for explicit device preferences with coreai-core 1.0.0.
For the optional ANE repair policy, use [the recovery wrapper](../../docs/README.md#ane-specialization-recovery).
The base runtime propagates load errors directly.

## Open an existing trusted program

Use `await runtime.load_prebuilt(path)` or `runtime.load_prebuilt_sync(path)`
only for independently verified `.aimodel` files or directories. The native
executor opens the supplied asset in place. The caller must keep it intact
and accessible. Adaptive neither authors a graph nor creates a graph cache
entry for this operation. Use `load` on Adaptive exports to verify their
manifest. After opening, call `runtime.require(kernel, *entries)` and
`runtime.describe(kernel)` before binding inputs. Never share a mutable
state dictionary between requests. The [speech frontend](../qwen3_asr.py)
shows one model with multiple functions and a single state per utterance.

## Graph identity and cache semantics

* Provide a stable graph ID, dependency versions, inputs, named entry schemas
  and all weights. Update the dependencies when a builder or captured
  constant changes. `freeze()` snapshots the actual bytes of each weight.
  Keys include weight order, names, storage and scalar types, shapes,
  content digests, graph options, constraints, toolchain and application
  signature. Use plain NumPy or ml_dtypes scalars without dtype metadata.
  `extra_meta` is diagnostic and a hit preserves the original metadata.
* Declare a subset of program inputs in `Graph.inputs`. Each declaration
  must match at least one usable entry by name, shape and dtype. Use native
  byte order. A dimension of `None` or `-1` is a wildcard. Prefill and decode
  may have different shapes for the same name. Additional controls are
  allowed. The actual function descriptors govern each launch. This
  binding canonicalizes scalar names before computing the graph key.
  Rebuild old exports that used NumPy aliases such as `f4` in descriptors.
  Native manifests use Core AI names such as `float32`.
* `Graph.static_shapes` maps entries to named concrete input shapes.
  For example `{"main": {"small": {"x": [1, 32]}}}` produces `main_small`.
  Use the generated entry names in `Graph.constraints`. Misspelled tensor
  names fail before publication. Check `runtime.entry_errors(kernel)` and
  `runtime.require(kernel, *entries)` before allocating state. Each state
  maps its name to `[dtype, *shape]`. The
  [test fixture](../../tests/apple/test_coreai_proj/accumulator.py) and
  [decoder compatibility code](../benchmarks/state_compat.py) use a private
  coreai-core 1.0.0 authoring attribute for mutation.
* Use a trusted local cache. `compile` returns the loaded kernel and
  `build`, `disk` or `memory`. `compile_without_load` returns a verified
  directory and its source without specializing. Both can try the next
  root on verification failure unless `COREAI_JIT_DISABLE_CACHE_FALLBACK=1`.
  Neither overwrites a damaged entry. Explicit `load(path)` checks that
  directory against the producer toolchain. `verify_asset(path)` does the
  same without opening functions. Use `runtime.verify_asset(path)` to
  pin the owning instance's toolchain, or pass `prefix=` to the module-level
  verifier. The system and bundled runtimes have distinct identities.
  Checksums detect corruption. Only use
  assets from trusted producers. The cache holds no Python code.
* The graph is shared across device preferences. Keep one runtime and
  memory cache per preference. `auto` and `default` delegate to the system,
  `cpu` requests CPU only, `gpu` and `ane` are preferences. A preference
  cannot establish per-operator placement. Apple's specialization cache
  remains under system control. Opening a published asset takes an exclusive
  marker lock, released before inference. `COREAI_JIT_TIMEOUT_MS` limits the
  lock wait (30000 ms by default, 0 waits indefinitely). It cannot interrupt
  a running SDK operation or bound local hashing and serialization time.
* Runtime defaults use the configured prefix (`COREAI` by default), then
  `ADAPTIVE_` fallback. `JIT_DEVICE`, `JIT_ENTRY`, `JIT_GRAPH_OPTIONS` and
  `JIT_EXECUTOR` are read at construction. Graph flags are JSON objects.
  Python canonicalizes environment defaults and per-call replacements.
  C++ callers supply canonical JSON directly. The entry defaults to `main`.
* Await outstanding calls before closing the runtime. Compile requests
  serialize per Python instance. `close()` drains builders and releases the
  runtime's references. Builders must not re-enter or close the runtime
  that submitted them. `COREAI_JIT_DRY_RUN=1` queues compile requests and
  skips launch. `compile_without_load` still waits for publication. A queued
  failure is surfaced by explicit close. The default resident limit is 16
  models per runtime. Set `COREAI_JIT_MAX_MODELS` to change it. Eviction
  drops only the runtime's reference to a model.
* The synchronous native client uses `compile_sync` and `launch_sync`.
  These methods wait for completion. Call them outside event loops.
  All bindings are checked before the Swift call. The Swift model lock
  serializes that model's launches. Different models can run independently.

## Native clients

`python -m adaptive_apple.coreai.build --native-only build/native` produces
the C header and dylib without pybind11. The C++20 [cache API](csrc/cache.hpp)
takes a recipe and an optional trusted author. Only the elected writer invokes
the author. Reading a committed hit requires no author, interpreter or shell.
Use `open_model` on a verified directory. Raw .aimodel paths require the
explicit raw flag and must come from a trusted source. See the [cache
consumer](../../tests/apple/test_coreai_proj/cache.cpp) and its [process-level
tests](../../tests/apple/test_coreai_proj/test_clients.py).
