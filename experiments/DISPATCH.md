# Dispatch cost on short requests

The purpose of this control is to separate three effects.

1. The original controller compares full request latency with execution-only calibration.
2. The timing revision feeds back the interval of the awaited model call.
3. The current revision also summarizes short calls into blocks and reuses unchanged device and plan information.

The client is identical in all builds. Use a generated residual function and a small text model. The same installed energy-and-latency plans are used for each revision. The application asks for performance. Energy is independently measured as a secondary outcome. No real user inputs or large models are needed.

## Protocol

Build `experiments/Dispatch.swift` against each revision in release mode. Link the same client source even if the earlier revision did not ship that file. For example, with the Xcode SwiftPM layout used on the test host, run the following in each checkout. Set `CLIENT` to an absolute path to this revision's Swift source and `OUTPUT` to a distinct executable path.

```sh
swift build -c release --build-tests -Xswiftc -enable-testing
BIN="$(swift build -c release --show-bin-path)"
xcrun swiftc -O -swift-version 6 -parse-as-library -I "$BIN" -L "$BIN" \
    -lAdaptiveInference "$CLIENT" -o "$OUTPUT"
```

Generate the synthetic assets and plans with [check_learning.py](README.md).
Use the same model paths and fixture directories as in that test. Use a fresh destination.
The executable accepts `MODEL PLAN_DIRECTORY CALL_JSON OUTPUT_JSON audit` to check
512 consecutive requests in each mode, including every output. A language
fixture ignores the graph request argument. The timing study uses the two
other modes, `frozen` and `dynamic`, and compares the first warmup and the
last timed output to the reference outside the measurement.

```sh
export PYTHONPATH="$PWD/experiments/speech"
python experiments/check_dispatch.py "$RUN/dispatch" \
   --original "$ORIGINAL" --timing "$TIMING" --current "$CURRENT" \
   --training "$RUN/learning" --text "$TINY" --fixtures "$ADAPTIVE_FIXTURES"
python experiments/check_dispatch.py "$RUN/dispatch" --verify
```

Each round includes all six conditions. Rotate once per round for six rounds
and alternate models. Start a fresh native process for every condition. Keep
the lock and power reader for the whole round. Recheck the plan selection,
duration and power coverage against the raw log. Use at least 12 warmups
and 450 ms, followed by at least two seconds. Exclude 300 ms from the front
and 100 ms from the back for power, require at least ten samples, and apply
the same background checks as the speech study. A contaminated round is
retained and rerun as a unit. A correctness failure stops the study.

Count all completed requests, actual changes of route and their observed reasons.
Include the client's identical per-call counter updates in the end-to-end time.
Report median, range and win count of within-round relative savings against
the original build, keeping the two modes separate. Absolute values for both
selected routes and both data sets remain in the JSON/CSV files. The cost
of calibration is reported separately. The experiment is a dispatch
microbenchmark and cannot establish speedups on long-running speech models.
