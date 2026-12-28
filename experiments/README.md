# Reproduction guide

The release library and CLI are Swift Package Manager products. The optional
`SpeechLab` executable in [Measurement](Measurement) drives the same Swift
model and engine for controlled experiments. Python in this folder constructs
test assets, computes independent references, controls isolated processes and
renders reports. Neither product imports these modules.

For the current speech importer use the [routing comparison](speech/ROUTING.md).
It compares five arms and a calibrated fixed control. Use revision
`c2ad3e1` to reproduce the older speech-v1 and speech-v2 experiments,
including the strict, transfer and duplicate-control plans below.
The default speech engine uses a freshly qualified speech-v4 plan for joint
placement. Pass the original `--decoder` preference to reuse a matching
speech-v3 plan. See [migration](../docs/MIGRATION.md#requalify-once).

The last complete implementation of the earlier research code is available
in the parent history at `79b5c0cbfae1c9cdee49273a76ff4e9be92837b4`. Use
`git archive 79b5c0c` to recover the historical reports, scripts and compiler
bridge in isolation. [oracles](oracles) retains just the graph constructors,
NumPy references and the version-checked mutation adapter needed here.

## Prerequisites

Use Apple silicon, macOS 27, a matching Swift toolchain and a local scratch
directory with adequate free space. The native products need no Python or
external frameworks. For the optional research suite, use Python 3.12 and
the versions in [requirements.txt](requirements.txt). Run from the repository
root with an empty scratch directory.

```sh
export RUN="$PWD/build/research"
mkdir -p "$RUN"
uv venv --python 3.12 "$RUN/venv"
. "$RUN/venv/bin/activate"
uv pip install -r experiments/requirements.txt
export HF_HUB_OFFLINE=1 USE_OS_COREAI=1
swift build -c release --build-tests -Xswiftc -enable-testing
BIN="$(swift build -c release --show-bin-path)"
python experiments/fixtures.py "$RUN/fixtures"
export ADAPTIVE_FIXTURES="$RUN/fixtures"
export ADAPTIVE_DENSE_UNITS=cpu,system,gpu,ane
export ADAPTIVE_TEST_CLI="$BIN/adaptive-inference"
swift test -c release --skip-build --no-parallel
python experiments/check_cli.py "$BIN/adaptive-inference" "$RUN/cli" --fixtures "$ADAPTIVE_FIXTURES" --power --family
```

To check automatic enrollment, use **only generated fixtures**. The first
command runs a function, a multi-stage pipeline (with and without device
annotations) and a small text model in
fresh processes, measuring preparation with `macmon`. The second command
reconciles all energy observations offline. The separate Swift test exercises
explicit opt-in learning without a meter. Run it on an idle host.

```sh
python experiments/check_learning.py "$RUN/learning" --binary "$BIN/adaptive-inference" \
    --fixtures "$ADAPTIVE_FIXTURES" --text "${ADAPTIVE_DENSE_MODEL:-$ADAPTIVE_FIXTURES/tiny}"
python experiments/check_learning.py "$RUN/learning" --verify
ADAPTIVE_TEST_LEARNING=1 swift test -c release --skip-build --no-parallel --filter automaticEnrollment
```

To test a **single asset with no sidecars**, create three synthetic exports
and launch the same native CLI for each. The third has two branches,
two differently shaped inputs and a residual that bypasses both stages.
The public metadata contains
independent sample splits and an unordered list of pure functions. The
test requires macmon, checks a third input against NumPy, attempts a
deliberately incorrect function, reloads both goals in fresh processes and
checks the refusal of an unqualified mixed route. The separate `--recheck`
pass runs every measured route on the third synthetic input and preserves
its generated outputs for independent review. Use an empty model
directory and a new output directory. The offline check needs neither the
models nor the power meter.

```sh
python experiments/check_topology.py "$RUN/topology" --binary "$BIN/adaptive-inference" \
    --fixtures "$RUN/composable"
python experiments/check_topology.py "$RUN/topology" --binary "$BIN/adaptive-inference" \
    --fixtures "$RUN/composable" --recheck
python experiments/check_topology.py "$RUN/topology" --verify
```

Check the [dispatch comparison](DISPATCH.md) separately from long speech
requests. To exercise online power feedback without downloading a model, use
the same release test build. The test drives a generated editable projection
through Accelerate and MPS, and requires a running local `macmon` executable
on `PATH`. The client checks only complete windows. The script starts and
stops the local sampler under the benchmark lock.

```sh
python experiments/check_feedback.py "$RUN/live-power"
python experiments/check_feedback.py "$RUN/live-power" --verify
python experiments/check_feedback.py "$RUN/stressed" --inject
python experiments/check_feedback.py "$RUN/stressed" --verify
```

The optional controlled test uses a separate identity. After calibration it
evaluates seven extra identical matrix products per call on the initially
selected route. The engine is unaware of the injection. The verifier checks
the measured slowdown, consecutive chip energy readings, alternative cost,
decision and output at the first switch. It fails if no switch can be
demonstrated on the host. This tests the response to an induced regression.
Keep those windows separate from ordinary latency and energy results.

To reuse an existing compatible two-layer test checkpoint pass `--model PATH`
to `fixtures.py`, set `ADAPTIVE_DENSE_MODEL=PATH` and pass `--text PATH` to
`check_cli.py`. The default creates random local parameters without a download.
The command-line integration check runs each invocation in a fresh process
with the Python environment removed. It exercises asset inspection,
specialization, explicit loading, calibration, plan import and independent calls.
`--power` starts a dedicated macmon sampler during graph calibration. Omit
that flag to exercise the latency fallback. The scheme for the executable
itself is described in the [public API guide](../docs/API.md).

Run the device-dependent tests alone on the host. The scripts that collect
formal timing and power acquire `/tmp/ane-optimization-benchmark.lock`
automatically. For other tasks, coordinate with other users of that lock.

### Verify temporary Metal buffer lifetime

Use a **single-process synthetic test** alongside the usual correctness tests.
Compile `Lifetime.swift` against the release library and run it outside other
benchmarks. This executable deliberately keeps one outer Objective-C pool
alive. Every projection is checked against the identity transformation. A
192 MiB cap on additional reported Metal allocations stops the loop early.
The extra per-call pool is the control. Inspect the JSON files for an early
stop or growth with request count. Sampling `currentAllocatedSize` at call
boundaries does not measure transient peak allocation or total resident memory.

```sh
xcrun swiftc -O -swift-version 6 -parse-as-library -I "$BIN" -L "$BIN" \
    -lAdaptiveInference experiments/Lifetime.swift -o "$RUN/lifetime"
"$RUN/lifetime" 4096 default "$RUN/ordinary.json"
"$RUN/lifetime" 4096 pool "$RUN/per-call.json"
```

## Reopen an indexed text package

Run this additional check on the **synthetic** fixtures above. Use the same
`--model` argument as for `fixtures.py` if using the earlier miniature
checkpoint. Only a temporary directory receives the index and the two small
exported programs. The native CLI checks the separate parameter and index
pins, evaluates four dense routes and four Core AI preferences for each of
two prompt lengths, and writes a single plan. All 48 measured windows are
calibration data. The separate comparison verifies correctness and actual
plan loading, with no speedup claims based on calibration results.

```sh
python experiments/indexed_text.py "$RUN/indexed" --binary "$BIN/adaptive-inference" \
  --fixtures "$RUN/fixtures" --work "$RUN"
python experiments/indexed_text.py "$RUN/indexed" --audit
```

Each of the 22 reloads runs in a fresh process. Eight fixed routes and three
objectives per length must reproduce the 16 greedy tokens obtained from an
independent full-history reference. This check uses `--token-fingerprint`
with synthetic text and does not store generated strings. Power validation
recomputes every energy observation from recorded samples. An independent
replay computes the three objectives, checks each candidate against the paired
reference and validates the chosen route and both estimates in the receipt.
Inputs include
8 and 32 tokens, each followed by one prefill prediction and 15 decode calls.

## Shape and state checks

These are correctness and startup probes. Three calls in a probe do not
establish steady-state speed. Use a new directory for each attempt.

```sh
python experiments/variants.py "$RUN/long" 1024 original heads fused
python experiments/validate_variants.py "$RUN/long" 1024 "$RUN/reload" original:ane --repeat 3
python experiments/validate_variants.py "$RUN/long" 1024 "$RUN/recovery" original:ane --prime "$BIN/adaptive-inference" --repeat 3
python experiments/variants.py "$RUN/variants" 32 original heads fused dynamic multi full explicit gated slice split_channels split_heads
python experiments/validate_variants.py "$RUN/variants" 32 "$RUN/check" original:gpu heads:ane fused:gpu dynamic:gpu multi:gpu full:gpu explicit:gpu gated:ane slice:gpu split_channels:gpu split_heads:gpu
```

The variant worker accepts `--build` for a non-default SwiftPM scratch path
and `--cache` for the SwiftPM cache. Each case gets a separate process group,
timeout, log, exit status, and a numerical result on success. A failure is
retained and causes a nonzero final status. Never try the dynamic slice-update
graph with an ANE preference. Authoring mutable buffers in this fixture uses
an internal interface guarded by `coreai-core==1.0.0`. Shipping Swift only
opens ready-made assets via public APIs.

Encoder checks use independent FP32 full-key attention. Decoder checks use a
full causal evaluation for each of two prompts followed by 16 distinct inputs.
Every prefix is compared to the appropriate causal output, including prompt
replacement and reset. Explicit KV adds checks on values and unused tails.
Native KV remains opaque, so successive outputs are the externally observable
test. The accuracy gate is finite values, matching shape and precision, and
relative L2 below 0.005. Failed variants are never installed by these scripts.

## Speech comparison

The experiment requires an existing quantized ASR package, its independently
supplied inventory SHA-256, 83 local 16 kHz mono PCM16 WAV files and a manifest
keyed by basename with `sha256`, `seconds` and optional English `reference`.
No audio, transcripts or weights are distributed here. The speaker split in
[speech/protocol.py](speech/protocol.py) is specific to this corpus. To
change data, preregister a new grouping before collecting observations.

```sh
swift build -c release --product SpeechLab
python experiments/speech/run.py all --binary "$BIN/SpeechLab" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
  --decoder ane --output "$RUN/controlled"
python experiments/speech/report.py "$RUN/controlled" "$RUN/report"
python experiments/speech/audit.py "$RUN/controlled" "$RUN/report"
python experiments/speech/check_browser.py "$RUN/report" --chromium "$CHROMIUM"
```

The phase argument can also be `probe`, `training` or `evaluation`. Use the same
output directory for these three successive phases. Never overwrite an
aborted worker. Preserve that attempt separately and reuse only its verified,
completed predecessors. For a completely system-selected reference use
`--decoder system` in a separate run. A guard termination is not a timed
result. A different decoder changes the experiment and the plan identity.

All timed arms transcribe from resident PCM to decoded text. They share the
same verified weights, input sequence, decoder, stopping criterion and fresh
state per request. Each paired round rotates both inputs and arms. The
calibration and qualification splits determine eligibility. The fixed
selection minimizes a median of frequency-weighted round totals. Automatic
plans use matched data per request class. A class without development
coverage uses the safe reference. The evaluation process independently
loads the plan and verifies the actual file digest.

[macmon](https://github.com/vladkens/macmon/blob/main/readme.md) supplies
timestamped system readings. The report retains the original watts, trims
300 ms and 100 ms at the two ends of each window, rejects sparse sampling
and multiplies the window mean W by mean request ms. No idle subtraction.
Identical power channels cannot establish per-operator placement. Use
paired differences within each round. The report also exposes each arm's
median, range and request-level P95. The independent audit replays the
power stream and rechecks every pairing, request and exported summary.

For a separate admission experiment run `SpeechLab replay MODEL PIN WAV_DIR
MANIFEST OUT.json ane cpu,gpu,system PLAN.json CLIP_INDEX` under the same
lock. This deliberately refuses one candidate before state mutation, then
releases it. All transcriptions are real. Its data is excluded from the five
timed arms.

## Multiple encoder implementations in a single native package

The CLI can also select among whole graphs and combinations of named
functions. The following example makes a disposable application package
from assets that passed the isolated checks. Keep the work directory
separate from the results because it contains generated weights.

```sh
python experiments/validate_variants.py "$RUN/long" 1024 "$RUN/encoder-check" \
  original:ane heads:ane fused:ane original:gpu heads:gpu fused:gpu
python experiments/compare_graphs.py "$RUN/encoder-measure" \
  --binary "$BIN/adaptive-inference" --assets "$RUN/long" --length 1024 \
  --attempts "$RUN/encoder-check/attempts.jsonl" --work "$RUN/encoder-package"
python experiments/compare_graphs.py "$RUN/encoder-measure" --audit
```

The gate binds the probe result to the fingerprint of each input asset.
The test uses different seeds for the isolated probe, native calibration,
qualification and final evaluation. It checks every forced route and both
automatic goals on an independent FP32 reference. The recorded power
windows measure Swift graph calls during calibration. The final CLI calls
confirm selection and numerical equivalence. They do not measure throughput.

## Length coverage supplement

One long clip can expose a numerical disagreement invisible on shorter
clips. Keep the original result intact. This separate experiment builds
24 longer clips without crossing the existing speaker groups. It uses
2–3 clips and a 200 ms silence between them. The 8 development, 8
qualification and 8 evaluation examples each cover 3 and 4 encoder windows.
Within a split, components can recur. These samples do not increase the
number of independent speakers.

Run the commands below only for the controlled cohort with a pinned neural
engine decoder and the original six eligible encoder/prefill combinations.
The program verifies the parent identity. The parent's short classes stay
intact. New classes are calibrated only on candidates that match the
reference on all 16 development and qualification inputs. Select a fresh
manual comparator by the same matched totals as in the main study.

```sh
python experiments/speech/long_inputs.py all --binary "$BIN/SpeechLab" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
  --decoder ane --parent "$RUN/controlled" --private "$RUN/private-joined" \
  --output "$RUN/long-speech"
python experiments/speech/report.py "$RUN/controlled" "$RUN/report" --supplement
python experiments/speech/report.py "$RUN/long-speech" "$RUN/report/long" --parent "$RUN/controlled"
python experiments/speech/audit.py "$RUN/controlled" "$RUN/report"
python experiments/speech/audit.py "$RUN/long-speech" "$RUN/report/long" --parent "$RUN/controlled"
python experiments/speech/check_browser.py "$RUN/report" --chromium "$CHROMIUM"
python experiments/speech/check_browser.py "$RUN/report/long" --chromium "$CHROMIUM"
```

The private directory contains WAV files. Exclude it and model packages
from portable reports. The plan in `long-speech/plan.json` contains both
the original short classes and the extension. The parent digest and the
source clips for every composition are checked separately.

## Current native speech plan

The first two studies retain the original `speech-v1` identity and apply a
token-only gate in `SpeechLab`. They cannot populate a production cache.
The native CLI obtains a separate `speech-v2` plan on the same weights,
using 36 calibration examples and 35 independent qualification utterances
including the composed development data. Only the development groups can
inform selection. The CLI writes to a new temporary plan directory. The
harness preserves the resulting plan, reloads it in a different process and
compares five arms on the same 28 previously held-out recordings.

```sh
python experiments/speech/deploy.py all "$RUN/strict" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" \
  --private "$RUN" --joined "$RUN/private-joined" \
  --cli "$BIN/adaptive-inference" --binary "$BIN/SpeechLab"
python experiments/speech/deploy.py audit "$RUN/strict" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech"
```

To separate preparation from service, `costs.json` includes the first-to-last
meter interval bracketing the CLI process. This contains setup, qualification,
warming, timing, publication and short sampler margins. Integrate total chip
power by the trapezoidal rule over that interval. Omit the estimate on a
long sampling gap. Compute illustrative break-even requests by dividing
that total time or energy by the median of the three paired absolute savings
against the direct reference. If a round did not save cost, or the route never changed, do not project a break-even point.
These are workload-dependent estimates. The individual formal window
comparisons still use trimmed sample means. A per-shape latency summary
does not assign per-shape energy from mixed windows.

### Repeating an earlier comparison after a controller change

The original controller first picked the lowest median and tested only
that one choice against the paired reference. A noisy winner could hide
a consistent runner-up. The revised controller screens every candidate
against the same reference before choosing. Both the margin and the
per-round costs remain identical. To repeat a study, point `--enrollment`
at the original native output folder. The command checks byte equality
of the plan, input assignment, schedule and fixed comparators. On an
unchanged build this measures repeatability.

```sh
python experiments/speech/deploy.py evaluate "$RUN/corrected" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" \
  --private "$RUN" --joined "$RUN/private-joined" --enrollment "$RUN/strict" \
  --cli "$BIN/adaptive-inference" --binary "$BIN/SpeechLab"
python experiments/speech/deploy.py audit "$RUN/corrected" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --enrollment "$RUN/strict"
```

## Transfer to new readers without refitting

Use an existing [LibriSpeech dev-clean](https://www.openslr.org/12/) archive,
published by V. Panayotov, G. Chen, D. Povey and S. Khudanpur under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The optional
`librispeech.py` experiment verifies the release checksum and selects one
1–30 s recording per reader by the smallest SHA-256 of the fixed string
`adaptive-generalization-1/` followed by the utterance ID. It uses the local
`flac` tool to decode lossless PCM16. Keep that folder private. Nothing from
these speakers can change a plan, determine a fixed comparator or set a
threshold. The probe checks the existing choices and records word errors.
A discrepancy for an eligible choice aborts this comparison. Each timed
window records warmup calls separately so decisions can be replayed.

```sh
python experiments/speech/librispeech.py "$LIBRISPEECH_DEV_CLEAN_TAR_GZ" \
  --previous "$MANIFEST" --private "$RUN/private-transfer"
python experiments/speech/transfer.py "$RUN/transfer" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --study "$RUN/strict" \
  --audio "$RUN/private-transfer" --previous "$MANIFEST" \
  --model "$ASR" --pin "$PIN" --binary "$BIN/SpeechLab"
python experiments/speech/transfer.py "$RUN/transfer" --audit \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --study "$RUN/strict"
"$BIN/SpeechLab" decisions "$RUN/transfer/evaluation.json" "$RUN/transfer/plan.json"
python experiments/speech/embeddings.py "$RUN/embeddings" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --study "$RUN/strict" \
  --private "$RUN" --joined "$RUN/private-joined" \
  --transfer "$RUN/transfer" --new-audio "$RUN/private-transfer"
```

The Swift replay compares decisions, explanations and feedback values
from all automatic requests with the original trace and plan. It does not
rerun inference. The separate embedding check reloads the actual encoder
on all four preferences, compares the rows consumed by the decoder and
saves only numerical errors. Drop both `--transfer` and `--new-audio` to
run the embedding check on the original and joined groups only.

## A prospective follow-up on two-window requests

The transfer comparison prompted a separate hypothesis. When all aligned
pairs improve, require lower marginal cost and retain the original paired
3% and dispersion tests. Compare that change with the unchanged controller
and the manually fixed route. The two Swift workers use the same release
flags and differ in a single comparison. The portable kit preserves both
implementations in `measured/v10` and `measured/paired`. Build the workers
in separate directories. The current directory also needs the release
tests built with testing enabled, as for the independent embedding check.

Use the same [OpenSLR release and license](https://www.openslr.org/12/)
for `test-other`. The importer checks the published MD5, converts losslessly,
and selects by the minimum hash of `adaptive-paired-1/` plus the utterance ID
within each eligible reader. Only inputs in the two-window class qualify.
The script refuses overlapping readers, repeated waveform digests or fewer
than 20 speakers.

```sh
for VERSION in v10 paired; do
  swift build --package-path "$KIT/measured/$VERSION" --scratch-path "$RUN/$VERSION" \
    -c release --build-tests -Xswiftc -enable-testing
done
python experiments/speech/paired.py --archive "$LIBRISPEECH_TEST_OTHER_TAR_GZ" \
  --transfer "$RUN/transfer" --audio "$RUN/private-paired"
python experiments/speech/paired.py "$RUN/paired-study" \
  --transfer "$RUN/transfer" --study "$RUN/strict" --model "$ASR" --pin "$PIN" \
  --audio "$RUN/private-paired" --private "$RUN" --build .build \
  --binary "$RUN/v10/release/SpeechLab" --candidate "$RUN/paired/release/SpeechLab"
python experiments/speech/paired.py "$RUN/paired-study" --audit \
  --transfer "$RUN/transfer" --study "$RUN/strict"
```

The six rounds use all permutations of the three workers. Each combination
gets a separate process and checks both warmup and timed responses. The
candidate needs at least five energy wins, median paired energy savings
strictly above both 3% and the median absolute deviation, and at most
3% median latency regression. Full token checks and embedding gates must
also pass. A positive result would qualify for a new five-arm evaluation.
This experiment alone cannot establish a fleet-wide gain.

## Final check with a new five-arm cohort

Record the outcome of the paired study and pin the release executable **before**
extracting this cohort. Use the same [OpenSLR release](https://www.openslr.org/12/)
for `dev-other`. The importer validates the published archive digest, then
chooses the smallest SHA-256 of `adaptive-confirm-1/` plus the utterance ID
for each reader with a 1–30 s recording. Every eligible reader must be
represented, with at least 20 readers overall. The selection has no window
count restriction. No additional fitting, power model or manual choice is
allowed. Pass the original public set and both prior study directories to
detect repeated readers or waveforms. The repeated comparison retains the
earlier 48-window enrollment plan byte for byte.

```sh
python experiments/speech/librispeech.py "$LIBRISPEECH_DEV_OTHER_TAR_GZ" \
  --confirm --previous "$MANIFEST" --private "$RUN/private-confirmation"
python experiments/speech/transfer.py "$RUN/release" \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --study "$RUN/strict" \
  --history "$RUN/transfer" "$RUN/paired-study" --previous "$MANIFEST" \
  --audio "$RUN/private-confirmation" --private "$RUN" --build .build \
  --model "$ASR" --pin "$PIN" --binary "$BIN/SpeechLab"
python experiments/speech/transfer.py "$RUN/release" --audit \
  --primary "$RUN/controlled" --extended "$RUN/long-speech" --study "$RUN/strict" \
  --history "$RUN/transfer" "$RUN/paired-study" --binary "$BIN/SpeechLab"
```

This separately checks the original embeddings for all four encoder
preferences. Each eligible encoder needs relative L2 below 0.005. For every
qualified route compare complete token digests with direct execution before
timing, during warmup and during measurement. Keep the two objectives
separate. Report the median of three matched savings and their range.
The ratio of two independently reported medians can give a different sign.

### Duplicate direct energy controls

Run the following separately if you want to measure repeatability on the
same cohort. Use the same binary as in your own preceding release study.
The command checks its digest, model, input order, calibration, direct route
and token oracle before comparing. Both copies of each control run through
the same direct path. Only the host knows which is A or B. Adaptive sees
the same calibrated plan and inputs. It receives no online power data here.

```sh
python experiments/speech/double_control.py "$RUN/duplicate" \
  --model "$ASR" --pin "$PIN" --audio "$RUN/private-confirmation" \
  --previous "$MANIFEST" --release "$RUN/release" --binary "$BIN/SpeechLab"
python experiments/speech/double_control.py "$RUN/duplicate" --audit \
  --release "$RUN/release" --binary "$BIN/SpeechLab"
```

Ten rounds balance the five positions and every ordered pair of adjacent
submissions. Each round sees one copy of the input set in each window.
Compare dynamic energy against the mean of the two direct replicas of
each control. Measure the absolute difference between the replicas as a
percentage of their mean. The descriptive threshold requires a median
saving above 3%, above its median absolute deviation and above the median
control discrepancy, at least eight energy wins and at most 3% median
latency increase. Report all windows separately from the original three
rounds. This comparison reuses the same speakers.

## Current speech routing study

Read the [decision rule and controls](speech/ROUTING.md) before timing. Use the same
release `SpeechLab` for the whole measurement. Keep the Swift test executable
in the scratch directory. The experiment host uses Python 3.12 and psutil
for orchestration, macmon for power, and the same Swift runtime as the app.
Playwright is only needed to test the resulting page. Keep recordings, the model,
tokenizer, references and app caches in a separate private folder.

For ordinary use, run `adaptive-inference calibrate` with your own examples
as described in [the API guide](../docs/API.md). The following longer protocol
serves an independent comparison. It isolates each calibration window in a
fresh process, retains interrupted windows and imports audited costs through
`adaptive-inference plan`. Neither benchmark nor automatic tuning runs
during an ordinary inference call.

For this study set `ASR`, `PIN`, `AUDIO`, `MANIFEST` to the existing speech
package, its trusted digest, the 83-file recording folder and its verified
JSON index. Set `SLR12` to the directory containing the three original
archives, and `HISTORY1`, `HISTORY2`, `HISTORY3` to the previously evaluated
recording manifests. These assets are not included. Do not silently substitute
new recordings for missing originals. To use different data, declare new
splits, independently verify speaker separation and recalibrate.

```bash
set -euo pipefail
export WORK="$PWD/build/routing"
PRIVATE="$WORK/private"
DATA="$WORK/results"
LAB=experiments/speech
SCRATCH="$WORK/swift"
mkdir -p "$PRIVATE" "$DATA"
swift build -c release --build-tests -Xswiftc -enable-testing --scratch-path "$SCRATCH"
BIN="$(swift build -c release --scratch-path "$SCRATCH" --show-bin-path)"
python "$LAB/test_routing.py"

# Recreate the historical calibration and reserved subsets, with no inference.
PYTHONPATH="$LAB" python - "$AUDIO" "$MANIFEST" "$PRIVATE/split" <<'PY'
import sys
from pathlib import Path
from types import SimpleNamespace
from deploy import selection
from host import load,store
from long_inputs import build
from protocol import partition

audio, manifest, directory = map(Path, sys.argv[1:])
primary, extended = directory/"natural", directory/"long"
primary.mkdir(parents=True,exist_ok=False)
extended.mkdir()
store(primary/"split.json",partition(load(manifest)))
build(SimpleNamespace(output=extended,private=directory/"joined",parent=primary,manifest=manifest,audio=audio))
record=selection(primary,extended)
store(directory/"selection.json",record)
print("Calibration sets",[(row['length'], len(row['examples']),len(row['qualification'])) for row in record['sets']])
PY

python "$LAB/routing_inputs.py" --public "$SLR12" --training "$MANIFEST" \
  --history "$HISTORY1" "$HISTORY2" "$HISTORY3" --private "$PRIVATE" --output "$DATA/panels"
MODEL=(--model "$ASR" --pin "$PIN" --binary "$BIN/SpeechLab")
FIT=(--selection "$PRIVATE/split/selection.json" --audio "$AUDIO" --manifest "$MANIFEST"
     --joined "$PRIVATE/split/joined" --joined-manifest "$PRIVATE/split/long/joined.json")
python "$LAB/routing_native.py" "${MODEL[@]}" "${FIT[@]}" --build "$SCRATCH" \
  --private "$PRIVATE/gates" --output "$DATA/gates"
python "$LAB/routing_calibration.py" "${MODEL[@]}" "${FIT[@]}" --cli "$BIN/adaptive-inference" \
  --private "$PRIVATE/training" --output "$DATA/training" --gates "$DATA/gates"

# Choose FIRST_WAV from a class represented by the plan.
python experiments/check_cli.py "$BIN/adaptive-inference" "$DATA/recognize" \
  --speech "$ASR" --pin "$PIN" --wav "$FIRST_WAV" --plan "$DATA/training/plan.json" --install
for cohort in primary replication; do
  INPUT=(--audio "$PRIVATE/$cohort" --panel "$DATA/panels/$cohort.json")
  python "$LAB/routing_native.py" "${MODEL[@]}" "${INPUT[@]}" --build "$SCRATCH" \
    --private "$PRIVATE/test-$cohort" --output "$DATA/test-$cohort"
  python "$LAB/routing_study.py" "${MODEL[@]}" "${INPUT[@]}" --training "$DATA/training" \
    --private "$PRIVATE" --output "$DATA/$cohort"
done
# Check calibration repeatability separately, without changing either test run.
python "$LAB/routing_calibration.py" "${MODEL[@]}" "${FIT[@]}" --cli "$BIN/adaptive-inference" \
  --private "$PRIVATE/repeat" --output "$DATA/repeat" --gates "$DATA/gates"
python "$LAB/routing_sensitivity.py" --first "$DATA/training" --repeat "$DATA/repeat" \
  --binary "$BIN/SpeechLab" --output "$DATA/sensitivity"
python "$LAB/routing_report.py" --training "$DATA/training" --gates "$DATA/gates" \
  --results "$DATA/primary" "$DATA/replication" --vectors "$DATA/test-primary" "$DATA/test-replication" \
  --sensitivity "$DATA/repeat" "$DATA/sensitivity" --replay "$BIN/SpeechLab" --output "$DATA/report"
python "$LAB/routing_browser.py" "$DATA/report"
```

All measurement drivers acquire the shared hardware lock themselves. A quiet
host, ample available memory and free disk space are required. The driver
waits before starting a window. An opt-in `ADAPTIVE_BENCH_EXTERNAL_CACHE=1`
allows an external workspace only when the project, output, home, temporary
directory and runtime caches are all off the startup device. In that case
the startup-disk reserve is 8 GiB plus the trial swap budget rounded up to
whole GiB (10 GiB for these timing trials). The default remains 15 GiB.
Allow 2 GiB on the results volume. Admission requires an extra 512 MiB on
both volumes. Logs record resource measurements for each attempt.
The host waits for six two-second samples with normal memory pressure,
at most 25% aggregate CPU use and 5000 MiB of available memory before
starting. A dedicated host may set `ADAPTIVE_BENCH_START_MIB` after
qualifying its heaviest requests separately. The minimum accepted value is
4608 MiB. This option only affects admission. The worker always monitors
available memory, pressure and swap independently. During the run, external
compute jobs, abnormal pressure, median CPU above 35% or three consecutive
CPU samples above 50% invalidate the window. Interrupted attempts stay on
disk. Reproduce the original host thresholds using the accompanying study
archive if comparing historical runs.

After an interruption rerun the same command
against the original folder. It checks completed windows against their raw
evidence. Increase `--attempts` if interruptions consumed the initial budget.
Use `--until 1` for a single paired round during setup. Incomplete studies
cannot pass the final audit. A numerical disagreement requires investigation,
not a retry to improve the result.

The report command rebuilds the plan and verifies request order, power
alignment, vector screens, all warm and measured output digests and the exact
decision logs. Omit `--replay` for a portable read-only audit without a Swift
binary. The original decision logs still have to match the measured counts.
Open `index.html` without a network connection. The same directory contains
`study.json`, `windows.csv` and `requests.csv`. When a window has to be retried, a separate `excluded.csv` records the
reason and any recoverable counter data. These rows never enter the timing
statistics. The requests file excludes token IDs, fingerprints and transcripts. Raw power logs and machine snapshots
stay with their individual run folders.

The report also estimates the gap between a single route and the cheapest
eligible route for each input class, holding costs at the first calibration
medians. Only the mix of input lengths comes from the evaluation panel.
This diagnostic does not use evaluation results to select a route.

The repeatability check compares the native initial decisions and costs for
each shape and goal, using only calibration observations. The first plan
remains frozen for both cohorts. Use `--logs "$DATA/sensitivity"` instead
of `--binary` to recheck the archived decisions without the measured Swift
executable. The sensitivity CSV shows cost differences on the second fit
only and cannot establish how either policy generalizes. The report verifies
that this repeat started after both evaluations. Omit the repeat and the
`--sensitivity` option for just the held-out comparison.

## Cross-request placement follow-up

Use an independent release with placement tracking and the original frozen
training table. Keep the two original result directories. Use a different
Swift scratch path for the new version. See [the placement protocol](speech/PLACEMENT.md).
Register the new binary and speaker panel **before** running any model on
the new inputs. Keep the resulting registration and a digest of it.

```bash
NEXT="$WORK/next-swift"
swift build -c release --build-tests -Xswiftc -enable-testing --scratch-path "$NEXT"
NEW="$(swift build -c release --scratch-path "$NEXT" --show-bin-path)/SpeechLab"
python "$LAB/routing_inputs.py" --transfer --public "$SLR12" --training "$MANIFEST" \
  --history "$HISTORY1" "$HISTORY2" "$HISTORY3" --output "$DATA/followup" --private "$PRIVATE"
META=(--registration "$DATA/contract.json" --training "$DATA/training")
FRESH=(--panel "$DATA/followup/transfer.json" --pin "$PIN" --binary "$NEW")
PREVIOUS=(--earlier "$DATA/panels/primary.json" "$DATA/panels/replication.json")
python "$LAB/routing_placement.py" register "${META[@]}" "${PREVIOUS[@]}" "${FRESH[@]}"
shasum -a 256 "$DATA/contract.json" > "$DATA/contract.sha256"
python "$LAB/routing_native.py" "${FRESH[@]}" --model "$ASR" --build "$NEXT" \
  --audio "$PRIVATE/transfer" --private "$PRIVATE/vectors" --output "$DATA/vectors"
shasum -a 256 -c "$DATA/contract.sha256"
python "$LAB/routing_placement.py" run "${META[@]}" "${PREVIOUS[@]}" "${FRESH[@]}" \
  --audio "$PRIVATE/transfer" --model "$ASR" --private "$PRIVATE" --output "$DATA/transfer"
python "$LAB/routing_placement.py" report "${META[@]}" --earlier "$DATA/primary" "$DATA/replication" \
  --results "$DATA/transfer" --gates "$DATA/gates" --vectors "$DATA/vectors" \
  --output "$DATA/placement" --replay "$NEW"
python "$LAB/routing_browser.py" "$DATA/placement"
```

The transfer report compares all arms within the second binary. The
`transitions.csv` table includes both original panels for context only.
Changes between consecutive requests and feedback changes within a request
class have separate counters. The new panel has its own accuracy check,
fixed control, results and exclusions. It cannot provide a second independent
replication for the new policy.

## Native integration checks with an existing speech package

Each process loads the actual Swift executable or test host. Choose two
different utterances in the supported format. The tokenizer oracle reads
the existing vocabulary and uses generated text only. It never writes a
copy of the vocabulary or the audio.

```sh
export ADAPTIVE_BPE_TOKENIZER="$ASR/tokenizer/tokenizer.json"
export ADAPTIVE_BPE_CASES="$RUN/bpe.json"
python experiments/tokenizer_cases.py "$ADAPTIVE_BPE_TOKENIZER" "$ADAPTIVE_BPE_CASES"
export ADAPTIVE_SPEECH_MODEL="$ASR" ADAPTIVE_SPEECH_PIN="$PIN"
export ADAPTIVE_SPEECH_FIRST="$FIRST_WAV" ADAPTIVE_SPEECH_SECOND="$SECOND_WAV"
swift test -c release --skip-build --no-parallel
python experiments/check_cli.py "$BIN/adaptive-inference" "$RUN/discovery" \
  --fixtures "$ADAPTIVE_FIXTURES" --text "$ADAPTIVE_DENSE_MODEL" --install --power --family
python experiments/check_cli.py "$BIN/adaptive-inference" "$RUN/recognize" \
  --speech "$ASR" --pin "$PIN" --wav "$FIRST_WAV" \
  --plan "$RUN/training/plan.json" --install
```

`--install` verifies native plan discovery under isolated application preferences.
For a standalone graph this checks an empty plan directory, native calibration
and installation, reuse by both goals in fresh processes, and safe handling
of a corrupted copy. The speech check also starts without a plan, then
imports an independently measured table. Select a WAV covered by the plan. The native CLI can load a plan explicitly or
use the installed entry. The test removes Python variables from the child
environment, compares the emitted bytes in memory and checks private mode.
Only timings, route decisions, test diagnostics and resource traces should be
shared. Check diagnostics for paths before publication. Token fingerprints
are linkable, even with text omitted. Only enable them for public fixtures.

## Complete recurrent requests

The same controller can compare recomputation, explicit state and multiple
native implementations within one workload. The experimental Python host
authors the test assets and computes independent FP32 outputs. The Swift
worker uses public APIs only. No script is called by the worker.

```sh
swift build -c release --product SequenceLab
python experiments/variants.py "$RUN/causal" 2048 full explicit gated slice shift reduce prefix pages
python experiments/validate_variants.py "$RUN/causal" 2048 "$RUN/causal-check" \
  full:gpu full:ane explicit:gpu gated:gpu gated:ane slice:gpu shift:ane reduce:ane prefix:ane pages:ane
python experiments/sequence.py "$RUN/decoder" --assets "$RUN/causal" \
  --length 2048 --work "$RUN/private-sequence" --cli "$BIN/adaptive-inference" \
  --binary "$BIN/SequenceLab" --attempts "$RUN/causal-check/attempts.jsonl"
python experiments/sequence.py "$RUN/decoder" --audit
python experiments/sequence.py "$RUN/competition" --study "$RUN/decoder" \
  --binary "$BIN/SequenceLab" --assets "$RUN/causal" --work "$RUN/private-sequence"
python experiments/sequence.py "$RUN/competition" --audit
python experiments/sequence.py "$RUN/confirm" --confirmation --assets "$RUN/causal" \
  --length 2048 --work "$RUN/private-confirm" --cli "$BIN/adaptive-inference" \
  --binary "$BIN/SequenceLab" --attempts "$RUN/causal-check/attempts.jsonl"
```

Each worker checks the final prompt query and every generated query before
timing. Every timed call also checks the materialized final query afterwards.
Full recomputation receives no future inputs. The prepared prompt and the
per-step bindings are outside the measurement. The Swift engine runs the
actual bindings, new session, state updates and output waits inside the
measurement. Neither the prefill nor the first-step diagnostic gets a
separate energy claim. Automatic choices come from measured full requests
on training seeds. A fresh process reads the plan, verifies the identity
and repeats the comparison on different seeds. Forced controls are chosen
for each goal and preference using training measurements only. The optional competition test uses an actual second
session and a shared state budget. The confirmation uses different seeds,
five rounds and at least six seconds per window with the same candidates.
Keep both sets of results, including any ranking reversals.

### Live energy feedback with fixed-size batches

Use separate seeds again to compare a frozen plan with one updated
from a live chip power log. The two controllers begin with identical
measurements and use independent histories for the one- and sixteen-step
requests. The job repeats this experiment on both the initial three-round
and confirmation five-round plans. Each arm rotates through twelve windows
of at least five seconds. Each window uses the same class and route.
The native worker waits for the readings, updates once using observed
mJ per request, and only then makes another decision. The update cannot
affect the window just measured. Warmup and meter flushing are excluded.
The host checks every timed output, reconstructs the energy from raw samples
and compares it with the online Swift observation.

```sh
python experiments/sequence_feedback.py "$RUN/live" --first "$RUN/decoder" \
  --second "$RUN/confirm" --binary "$BIN/SequenceLab" --assets "$RUN/causal" \
  --work "$RUN/private-live"
python experiments/sequence_feedback.py "$RUN/live" --first "$RUN/decoder" \
  --second "$RUN/confirm" --audit
"$BIN/SequenceLab" replay "$RUN/live/result.json" \
  "$RUN/decoder/plan.json" "$RUN/confirm/plan.json"
```

### Repeated frozen reference

Run the following follow-up separately. In each round the Swift worker
executes two identical frozen windows and one live window. The order covers
all six permutations twice. Two fresh seeds keep it distinct from the first
run. The offline analysis labels the frozen windows A and B. Scale both
their absolute difference and the live reduction by their arithmetic mean
within that round. This gives a control for run-to-run energy variation.
A stable difference between identical routes cannot be taken as evidence
that the online controller identified a better route.

```sh
python experiments/sequence_feedback.py "$RUN/repeat" --control \
  --first "$RUN/decoder" --second "$RUN/confirm" --binary "$BIN/SequenceLab" \
  --assets "$RUN/causal" --work "$RUN/private-repeat"
python experiments/sequence_feedback.py "$RUN/repeat" --control --audit \
  --first "$RUN/decoder" --second "$RUN/confirm"
"$BIN/SequenceLab" replay "$RUN/repeat/result.json" \
  "$RUN/decoder/plan.json" "$RUN/confirm/plan.json"
```

### Applying the shared-power filter

The third independent window study adds a controller that consumes
`Scheduler.observeSharedPower`, alongside the raw-energy controller and two
identical frozen submissions. Use another pair of inputs, without changing
either calibrated plan. The four positions rotate in a balanced order
for each condition. Keep all 192 windows, including periods with no route
change. The replay command also accepts the two older traces. It compares
the alternative decision only to the point where it would choose another
route. No later counterfactual cost is observable from those traces.

```sh
python experiments/sequence_feedback.py "$RUN/shared" --shared \
  --first "$RUN/decoder" --second "$RUN/confirm" --binary "$BIN/SequenceLab" \
  --assets "$RUN/causal" --work "$RUN/private-shared"
python experiments/sequence_feedback.py "$RUN/shared" --shared --audit \
  --first "$RUN/decoder" --second "$RUN/confirm" --binary "$BIN/SequenceLab"
```

Compare the two online controllers in each round and use the mean of
the frozen repetitions for a second comparison. A clear gain requires
different routes, ten or more energy wins, median energy savings above
3%, above the median absolute deviation and above typical differences
between replicas, with no more than a 3% median latency penalty. Treat
identical routes as evidence about variability only.

## Post-study checks on the same recordings

These checks reuse the original split. Extended coverage uses the verified
short and long plans together. The drift scenario changes input order and
repetition, without simulating device load. Feedback compares raw and
work-adjusted latency on the same executable. All three groups receive
identical prompt order. The only extra metadata comes from the development
set's completed counts. Do not treat repeats as independent new recordings.

```sh
for check in coverage drift feedback; do
  python experiments/speech/recheck.py "$check" "$RUN/$check" \
    --primary "$RUN/controlled" --extended "$RUN/long-speech" \
    --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" \
    --binary "$BIN/SpeechLab"
done
python experiments/speech/prepare.py "$RUN/native-speech" --binary "$BIN/adaptive-inference" \
  --model "$ASR" --pin "$PIN" --audio "$WAV_DIR" --manifest "$MANIFEST" --private "$RUN"
python experiments/speech/prepare.py "$RUN/native-speech" --audit
python experiments/overview.py "$RUN/report" --encoder "$RUN/encoder-measure" \
  --strict "$RUN/strict" --corrected "$RUN/corrected" --transfer "$RUN/transfer" --embeddings "$RUN/embeddings" \
  --decoder "$RUN/decoder" --coverage "$RUN/coverage" --drift "$RUN/drift" \
  --confirm "$RUN/confirm" --competition "$RUN/competition" \
  --feedback "$RUN/feedback" --reloads "$RUN/reload" "$RUN/recovery" --chromium "$CHROMIUM"
```

The CLI preparation test uses all single-window development and qualification
examples, then checks the same independent request under both goals. Plans
are installed in a temporary directory. The overview reads previously audited
outputs and embeds all graphics in `overview.html`. Re-run the overview command
with `--verify` to check the page against the original data. The optional
browser check switches all four baselines and compares each displayed saving
with the individual rounds. Add
`--paired "$RUN/paired-study" --live "$RUN/live" --release "$RUN/release"` to
include the two-window comparison, live energy study and final five-arm run.
Use `--duplicate "$RUN/duplicate"` to include the two repeated direct controls.
Use `--repeat "$RUN/repeat" --text "$RUN/indexed"` for the repeated frozen
control and text package. Add `--shared "$RUN/shared"` for the independent
shared-chip feedback comparison. The optional `--client` flag accepts the raw
external Swift consumer results from the portable kit. The portable kit also passes `--diagnostics` to
include protected exits from the initial system decoder attempts. Browser checks
are optional and use a local Chromium executable in offline mode.
