# Can automatic routing beat a tuned fixed route?

This is a full-request comparison on a single machine. Choose the plans before opening the two evaluation sets. Scripts under `experiments/` collect and audit measurements. The app, model adapter, admission checks, execution engine, scheduling and decision replay run in native Swift.

## Questions

1. How much does an optimized submission order buy over a direct greedy call to the same exported Core AI programs?
2. Can automatic selection retain that benefit without a manual route, and beat a competent fixed route?
3. Does live feedback improve on the same plan with feedback disabled?

Measure performance and energy separately. The primary metrics are mean request latency for the performance goal and chip mJ per request for the energy goal. Report both axes in every cell. Report P95, throughput, watts and phase timings as diagnostics. Do not select a winner from a different goal, a different recording mix or a different round count.

## Five arms and a stronger control

| Arm | Entry | Choice |
| --- | --- | --- |
| reference | Direct Core AI | System encoder, ANE decoder preference, greedy prefill |
| manual | Direct Core AI | Same preferences, historical hand-tuned padded prefill |
| fixed | Adaptive | Exactly the manual route |
| frozen | Adaptive | Qualified plan by input class, feedback off |
| dynamic | Adaptive | Same plan, feedback on |
| challenger | Direct Core AI | Best single route for the known input mix, selected using training costs only |

The first five arms retain the previous study's meanings. The sixth prevents a weak control from making automatic selection look unusually good. Within each panel and goal it minimizes the mean of per-class training medians, weighting by the known input class counts. It must pass every represented class. A tie between a policy and its own fixed route is useful, but cannot establish a routing advantage. Fixed minus manual measures the combined effect of the engine and run-to-run variation. Frozen versus dynamic isolates online feedback only if their choices diverge.

## Inputs and qualification

Reuse the installed model, device, model digest, decoder preference, and a single release worker. Qualify 36 examples and 35 reserved inputs across one to four encoder windows. Compare every encoder preference against the system encoder on every sample. Require finite values and relative L2 below 0.005 on the embeddings consumed. For every remaining route require the same generated token sequence and termination token as the direct reference. Retain the reason for every rejection by class.

Only the 36 examples enter calibration timing. Rotate eligible candidates for three rounds per class. Every window uses the same order within a class. A new process reloads the same programs and binds one route per calibration window. The measurements describe resident requests. Exclude asset verification, model load, audio file I/O, metric calculation and output hashing. Include features, state creation, encoding, prefill, autoregressive generation, text decoding, and any engine decision and feedback. The training observations go through the public `adaptive-inference plan` importer. Recompute the table independently from the raw windows before evaluation.

The evaluation sets are 48 duration-stratified utterances and 36 independently sampled utterances from three existing [LibriSpeech releases](https://www.openslr.org/12/). Use one recording per reader and disjoint readers between panels and training. Exclude previously measured utterances. Earlier historical tests may have used other recordings from these readers. Record the sampling seed, input digests, lengths and order before computing evaluation outputs. Test the final comparison on both sets even when the first is negative.

## Execution

Use 12 paired rounds per goal and panel. Rotate six arms using a balanced Latin square and its reverse. Alternate goal order by round. Permute utterances deterministically between rounds and preserve the same order across all arms within a round. Use fresh processes, with at least 12 warmup requests and 450 ms before each window. Keep warm feedback inside the same engine for the following timed requests. The six arms see identical input distributions. Do not carry state across recordings. Reject a changed plan, changed input, missing decision or disagreement with native decision replay. Check every warm and measured sequence including the final token. Count reference word edits against the supplied English text separately. Token parity measures fidelity to the reference, not transcription accuracy.

Hold the shared benchmark lock. Record background activity, OS memory pressure and the resource snapshots. Wait for 12 seconds of quiet before a timing process. Reject an entire affected window on external build/inference activity, memory pressure or median total CPU use above 35%. Retain failures and retry interrupted windows at the same position. A correctness error stops the study. No filtering by measured latency, power or relative result.

Use macmon at 100 ms. Require at least 2 seconds and 10 aligned samples per window after trimming 300 ms at the start and 100 ms at the end for power. Multiply the mean chip W in each window by the same window's mean request ms. Keep idle and other system consumption. Power is a chip-wide estimate. Device preferences and CPU, GPU and ANE counters cannot identify individual operator placement. Offline macmon data are unavailable to live feedback. Never infer measured joules from latency. Distinguish a calibrated initial decision from an actual live route change.

## Decision rule

Within each round compute 100 × (control − dynamic) / control. Positive values are savings. Report the median, min, max and win count. For each panel require at least 10 wins out of 12 and a median strictly above the largest of 3%, the median absolute deviation of the paired gains, and the median absolute percent difference between manual and fixed for the same metric. Require both panels to pass independently and actual route differences to claim a stable routing gain. A simultaneous latency and energy claim must pass both metrics. Show the third-smallest through third-largest gains as a descriptive interval. The rounds repeat recordings on one machine and do not support population-wide inference. Show per-shape latency as a diagnostic only. The meter integrates whole mixed windows, so no per-shape energy can be inferred from those samples.
