# Migrating to the Swift package

The Swift package replaces the Python distribution and the bundled Python
extension. Applications link `AdaptiveInference`. The command keeps the
name `adaptive-inference`. Its arguments, supported platforms and result
types have changed. The previous research tree is preserved in Git at
`79b5c0cbfae1c9cdee49273a76ff4e9be92837b4`. Keep an existing Python
installation separate if another application still depends on it.

## Switch the executable

Build on an Apple silicon Mac with macOS 27 and a matching SDK. Use the
path printed by SwiftPM to avoid selecting the older executable in a
virtual environment. Start with a trusted package and a private empty
directory for any new plans.

```sh
swift build -c release --product adaptive-inference
BIN="$(swift build -c release --show-bin-path)/adaptive-inference"
export ADAPTIVE_PLAN_DIRECTORY="$WORK/plans"
"$BIN" profile --save "$WORK/hardware.json"
"$BIN" inspect "$MODEL"
```

`WORK` is an existing, writable application directory. The environment
override affects the CLI. In a Swift application pass a `PlanDirectory` to
`LoadOptions`. Keep the application directory outside the model directory.

| Previous use | Native replacement | What to check |
| --- | --- | --- |
| `python -m adaptive_inference profile` | `"$BIN" profile` | Read static capabilities separately from the live resources in a receipt. |
| `inspect` | `"$BIN" inspect "$MODEL"` | Check the model kind and pin the trusted inventory independently. |
| `generate --device cpu --max-new-tokens 8` | `generate "$MODEL" "$TEXT" --route cpu/paged --max 8` | Greedy output. Use `cpu/full` for recomputation or `cpu/fused` for shared projections. |
| `generate --device mps` | `generate "$MODEL" "$TEXT" --route mps/paged` | Projection uses MPS directly. Attention and sampling use the host. |
| Explicit Core AI text device | `generate ... --route ID` | The index must describe the prefill and decode functions for that prompt length. Use the exact ID from a qualified plan. |
| `transcribe --encoder ane` | `transcribe "$ASR" "$WAV" --mode fixed --encoder ane --decoder ane` | Explicit overrides bypass numerical qualification. The measured ASR encoder failed this preference. Keep automatic qualification for normal use. |
| Automatic selection | `--goal performance` or `--goal energy` | Omit explicit routes. The dynamic loader looks for matching measurements, then bundled examples. Without either it uses the reference. Pass `--learning disabled` to skip automatic setup. |
| `--jit` and legacy cache or graph controls | `ProgramStore`, `TensorGraph`, `ProgramPages`, `SequenceWorkload` | Declare equivalent programs and legal handoff boundaries in the importer. There is no flag that compiles a Python graph in the app. |
| Python experiments and reports | [Research suite](../experiments/README.md) | The experiment environment is optional. The CLI and Swift library do not load it. |

The old streaming iterator has no source-compatible replacement.
`ModelHandle.generate` returns the completed `Generation` and a receipt.
An application that consumes logits token by token can own a `TextSession`
from `Qwen2.session`, or a `TextProgramSession` from an exported program.
A failed partially written session requires a fresh prefill.

## Keep the existing model bytes

- Existing standalone Core AI programs need no changes. For a new export
  you can embed independent examples and name composable pure functions
  in [creator metadata](API.md#discovering-paths-in-one-program). All
  scheduling and plan storage stay outside the model.
- Use the existing ASR export directory and its trusted inventory digest.
  Keep any PCM inputs, decoded text and preferences under the caller's
  ownership. Every transcription creates its own decoder state. Never copy
  a recorded state or a compile cache between applications.
- For supported dense models keep the configuration, tokenizer, tensor
  files and shard index together. The importer validates their shapes and
  byte ranges. Dense CPU parameters are expanded to Float32. Account for
  both the expanded footprint and live state. The synthetic two-layer
  checkpoint exercises the contract without a model download.
- An optional `programs/index.json` needs its own digest when using a
  trusted weights digest. A plan for a different program set is invalid.
  The SDK can reuse an existing compatible device specialization. Its
  lifetime belongs to the system.
- For arbitrary prebuilt graphs, use the public function or family format
  in [the API guide](API.md). For new weight formats supply an importer.
  The library never executes code from the model directory.

## Requalify once

Keep earlier reports as historical evidence. Build a plan with the native
calibrator on representative requests and a separate qualification set.
The default speech importer uses `speech-v4` for joint encoder and decoder
selection. To reuse a compatible `speech-v3` plan, pass the original
`--decoder UNIT` or `LoadOptions.preference` explicitly for both calibration
and inference. To enable automatic pairing, omit the pin and requalify.
Both revisions include causal prefill overlap and the final stop-token check.
Earlier `speech-v2` plans qualified another set of routes. `speech-v1`
compared only generated IDs. Automatic discovery skips incompatible identities. Supplying an incompatible plan
explicitly fails. Rebuild the plan without changing its revision by hand. The command
`calibrate MODEL INPUTS.json --save PLAN.json` writes a candidate file.
Point `--plan` to that file during independent validation. Omitting `--save`
during calibration installs the plan for automatic discovery.

The dense text executor with MPS uses `dense-text-v2`. Measurements before
that revision could include temporary Metal buffers retained across requests.
Editable graphs now use `tensor-graph-v7` with a typed IR and shape-specific
preparation. File imports use `editable-2/` or `onnx-1/` as a revision prefix. Recalibrate older editable plans including
host-only graphs. Plans for composed Core AI functions change if their
candidate lists change. Weight and program files are unchanged.

Dynamic scheduling can now keep a compatible placement from the preceding
completed request across shape classes. Existing measurements stay valid.
To compare independent per-class choices, select frozen mode. Applications
using `Engine` need no additional calls. Standalone schedulers can opt in by
calling [`recordCompletion(_:for:)`](API.md#consecutive-requests-with-different-shapes)
after success. Count a switch within a class separately from a change of
device preference across adjacent requests.

For reliable chip-energy decisions, supply a trusted power log during
calibration or a native meter in the application. Review `calibrated`,
`objective`, `route` and `reason` before interpreting reductions. Inspect
the independent comparison in [the local results](RESULTS.zh.md) for
limits on extrapolating from synthetic models and short samples.
