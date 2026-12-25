# Implementation evidence

The original experiments used the DeepJIT fork, starting from upstream
`ca6c35fdbf9d925980261c4b4361373931d92d1d`. The current runtime has no source, link, package or
environment dependency on that fork. Its historical smoke tests remain linked
for provenance. The native tensor and model bridge was adapted under the
[MIT license](../LICENSE) from the fork's revision
`5d0906cf56c50756d29f33ae971644b3578dc32a`. The current C++ recipe cache,
publication API and Python host live here and build without that checkout.
Historical numbers below refer to their original versions.

## Native backend and optional Python package

The [Python binding](../adaptive_apple/coreai/README.md) supplies a registered
author to a C++ transaction in [cache.hpp](../adaptive_apple/coreai/csrc/cache.hpp).
SHA-256 covers the four length-prefixed recipe fields. A per-key advisory lock
protects election and publication by same-volume directory rename. A separate
marker protects specializations. The host owns the bounded per-runtime model
pool and optional background builders. The Swift bridge validates and specializes it at
load time. A standalone C++ consumer can open the same export without
the binding. The [client tests](../tests/apple/test_coreai_proj/test_clients.py)
check the linked and loaded libraries, start consumers with an empty PATH
and verify the results in fresh processes.

Both executors use canonical scalar names. They can share a graph when
their producer toolchains match. The [compatibility tests](../tests/apple/test_coreai_proj/test_compatibility.py)
also exercise the bundled runtime's distinct identity. With the system
runtime of coreai-core 1.0.0 the adapter requests explicit default
specialization. Omitting options failed to open small FP16 functions on
our test machine. SDK behavior on other configurations may differ.

## Sources checked on 2026-12-24

The links below describe the design inputs. [Local observations](RESULTS.zh.md) are measured separately. Reference heads were inspected independently of the installed wheel.

| Primary source | Decision and implementation | Check |
| --- | --- | --- |
| [WWDC26 324](https://developer.apple.com/videos/play/wwdc2026/324/) and [326](https://developer.apple.com/videos/play/wwdc2026/326/) | Keep serialized programs independent of device specialization. [Bridge](../adaptive_apple/coreai/csrc/Bridge.swift) holds each model and its functions. Request-owned SDK state lives in [Session](../adaptive_apple/benchmarks/session.py). AOT is out of scope. | The same disk entry loads under different preferences. [Lifecycle](../adaptive_apple/benchmarks/lifecycle.py) separates build, load and first launch. |
| [Authoring](https://apple.github.io/coreai-torch/main/coreai-core/tutorials/construct-a-graph.html), [running](https://apple.github.io/coreai-torch/main/coreai-core/tutorials/run-an-aimodel.html) and [Python API](https://apple.github.io/coreai-torch/main/coreai-core/api/coreai.html) | The installed 1.0.0 facade already exports graph and math ops. Use `ai.Module.create()`, `@ai.graph`, `Annotated[ai.Value, ai.TensorType(...)]` and `ai.AIProgram.save_asset`. `AIModelAsset` is in authoring. Use the async one-shot `rt.AIModel.load(path, options)`, synchronous `load_function(name)`, then `await fn(inputs, state=state)`. | [smoke.py](https://github.com/elloray/DeepJIT/blob/68a046400bc9a9c3252b89dd66598b9cad71263c/apple/examples/coreai/smoke.py) wrote a directory and returned [0, 2, 4, 6] in a different process. [basic.py](../adaptive_apple/benchmarks/basic.py) returned [1, 2, 3, 4] through C++. |
| [Apple ANE article](https://machinelearning.apple.com/research/neural-engine-transformers) and [attention reference at 590eb359](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py) | [graphs.py](../adaptive_apple/benchmarks/graphs.py) uses 4D channel-first FP16 1×1 projections, one K transpose, key-axis softmax, optional per-head splits and QKV fusion. | [reference.py](../adaptive_apple/benchmarks/reference.py) independently evaluates token-major FP32 QKᵀ with last-axis stable softmax. No legacy conversion dependencies. |
| [WWDC26 325](https://developer.apple.com/videos/play/wwdc2026/325/) | Compare rewrites against the same graph semantics. Keep static graphs for each length and one dynamic control with a negative dimension. | Inspect per-length cache origins, errors and system telemetry. Explicit preferences are requests to the system scheduler. |
| [coreai-models catalog at 14b40fd9](https://github.com/apple/coreai-models/blob/14b40fd98a998f275e00d8f9027e36d6adf9c08d/models/README.md) and [VLM export](https://github.com/apple/coreai-models/blob/14b40fd98a998f275e00d8f9027e36d6adf9c08d/python/src/coreai_models/vlm/export.py) | The catalog describes prefill, decode, KV and fixed states. The export path supplies named KV buffers through its converter. Direct authoring 1.0.0 exposed no equivalent public mutation annotation. Isolate that annotation in [state_compat.py](../adaptive_apple/benchmarks/state_compat.py). Preserve other argument attributes. | The loader compares actual state names for each entry with the graph schema. The isolated test checks every step, a second session and replacement prompts. |
| [coreai-torch at 0ab1e0bc](https://github.com/apple/coreai-torch/tree/0ab1e0bc8270f845d2006e41aa5707ad8c58e889) | TorchConverter can lower exported programs through decompositions or registered lowerings. The necessary operations are available directly from the installed facade. | Build and test in a venv without PyTorch. The private import is confined to the version-gated example. |
| [macmon at ee660bb4](https://github.com/vladkens/macmon/blob/ee660bb486d97f2b7a7a304a827223ebbc4a0227/readme.md) | Confirmed 0.12.3 pipe interval is milliseconds. [power.py](../adaptive_apple/benchmarks/power.py) reads timezone-aware ISO timestamps and chip, CPU, GPU and ANE power in watts. | [report.py](../adaptive_apple/benchmarks/report.py) recomputes trimmed integrals from raw samples before writing results. The portable tests cover missing and short windows. |

## State correctness

The cached graphs share one serialized model with two functions. Prefill is causal. Each decode step masks unused positions including the slot about to be written, then appends the current K and V exactly once for attention. A separate update is visible to the next call. The state has capacity rounded up to 32 slots after reserving 16 tokens. The gated update and the GPU-only slice update share this read path. Explicit KV keeps the output NDArray for the next call. It does not convert it to NumPy.

During bring-up on this host the first version ignored the state argument during prefill. The native compiler terminated in `ReadHandleOpPattern::matchAndRewrite` (SIGSEGV). Preserving the unused tail from the input state instead of manufacturing a zero constant made the same native variants load and pass stepwise comparisons. Fresh prompts allocate fresh buffers. This is a local workaround, with no inference about the root cause inside Apple's compiler. The previously reported ANE dynamic slice failure was not intentionally reproduced. Candidate enumeration excludes that combination before loading. [layouts.py](../adaptive_apple/benchmarks/layouts.py) separately probes two split K/V representations and reduction-based single-query attention. Those experiments are outside automatic selection.

## Review checklist

* [Integration tests](../tests/apple/test_coreai.py) exercise both compile paths, explicit load, memory identity, concurrent thread/process first use, dry-run draining, environment overrides, signatures, different weights, corruption, failed builds and disk reuse with no callable.
* `tests/apple/test_routing.py` covers paired EDP, incomplete measurements, rejection, reload, stale plans, noisy ranges, request confirmation and missing power.
* `tests/apple/test_workloads.py` exercises isolated workers on the device. `tests/apple/check_report.py` optionally exercises generated pages with Playwright and an offline Chromium instance.
* A plan may lose on a different input or under different background load. Evaluation does not overwrite calibration. Treat missing data or failed candidates as unqualified. The controller prioritizes preserving raw evidence over hiding regressions.

## Specialization recovery and energy routing

[The Apple runtime](../adaptive_apple/runtime.py) owns both opt-in policies.
It uses the public compile, load, graph snapshot and verification APIs of
[this package's binding](../adaptive_apple/coreai/__init__.py).
The session pins its native model and uses the same published graph
on a recovery retry. See the [usage guide](README.md#ane-specialization-recovery).

The macOS 27 SDK exposes [AIModelCache](https://developer.apple.com/documentation/coreai/aimodelcache)
and [specialization management](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching).
Python coreai-core 1.0.0 lacks per-entry eviction. Our [Swift helper](../adaptive_apple/ane_cache.swift)
loads into the Python process to share its app identity. It takes the source
URL and neural engine preference and never opens a private system cache path.

1. For an explicit ANE preference, require both a typed `FunctionLoadError`
   and the known Foundation marker. Both executors distinguish lookup from
   model opening and descriptor validation. A static family qualifies only
   when all its lookups fail. No launch or state mutation is retried.
2. A failed compile has no public path, so resolve the original frozen graph
   with compile_without_load and a builder that refuses to regenerate it.
   An explicit load already identifies its directory.
3. In a worker, lock the committed marker used by the native loader. Verify the manifest,
   toolchain and asset again. Reopen the model with the same preference and
   check every declared function. An open failure, a different error or a
   partially usable family stops the repair. If all functions reopen, skip
   mutation. Another process may already have fixed the specialization.
4. Only when every lookup still fails with the matching SDK error, invalidate
   the one ANE specialization or prime the verified model in a temporary child
   home with a 60-second timeout. The child never requests the parent's lock.
   Release the marker before requesting one normal backend retry.
   Keep the diagnostic on the runtime so native kernels need no wrapper.

[Portable tests](../tests/apple/test_recovery.py) cover concurrency and failure
isolation. [Device tests](../tests/apple/test_recovery_device.py) inject a stale
lookup but use actual SDK models, the selected repair, a real backend reload
and a numerical assertion. A successful ordinary reload alone does not
demonstrate a repair.

The original decoder energy decision guarded only the first baseline. In a field with several competitive alternatives, compare complete requests by matching round numbers. For each peer, let the gap be its energy minus the energy of the median winner. Two cases qualify for a tie-break.

* The difference of the two medians is at most 3% of the winning median.
* The peer wins or ties in at least one matched round, and the median paired gap is no larger than its median absolute deviation.

Only accept a peer whose slowest mean latency beats the winner's fastest mean latency and whose maximum round energy is no higher. Prefer the lowest maximum energy among these peers, breaking ties by median energy. Keep the existing baseline protection when it explicitly retained a baseline. This policy does not infer a hardware or length threshold. The evaluation seed never participates in fitting. The current policy is version 3. Report replay distinguishes the paired energy policy in suite 1 from the stable candidate order in suite 2, which both used version 2. Version 1 is also available for offline audit.

After [building with the optional Swift helper](README.md#ane-specialization-recovery), use a fresh output directory to keep the first measurements intact.

```sh
R="$D/build/reload-energy/verified"
python -m adaptive_apple.benchmarks.benchmark all --out "$R" --encoder 1024 --decoder 2048 \
  --calibration-seed 1911 --evaluation-seed 3721 --evaluate-all --invalidate-ane-cache
python -m adaptive_apple.benchmarks.report "$R"
python -m adaptive_apple.benchmarks.route decoder 2048 --goal energy --steps 16 --out "$R" --invalidate-ane-cache
```

The two seeds and their adjacent session seeds must be disjoint. The extra evaluation flag measures all qualified peers on independent full requests even when a plan did not select them. Per-window JSON records the graph cache origin and whether specialization recovery was needed.
