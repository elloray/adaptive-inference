# Delivery and acceptance plan

Each row names a hypothesis and an exit test. Independent correctness work can proceed while a device or weights are missing. Synthetic results never satisfy a real-model exit test.

| Phase | Hypothesis | Evidence required to advance |
|---|---|---|
| 0 · audit | Prior measurements can be reproduced without another large sweep | Recompute archived windows and failure counts, replicate the isolated SDK smoke, map integration points and limits |
| 1 · profiling | Execution checks give more useful capability data than device names | No-download profile CLI, fresh resource readings, versioned cache invalidation, serialized synchronized CPU, Metal and preferred Core AI probes with reference checks and raw times |
| 2 · baseline | A future user-selected local checkpoint fits the budget | Offline tokenizer and safetensors, prefill then single-token decode, KV/logits against full recomputation, streamed text, cold/warm timing and MLX-LM where installed |
| 3 · adapters | A common completion contract preserves correctness | Compare supported CPU, GPU and ANE-preferred graphs against one reference. Record unsupported combinations and failures |
| 4 · specialization | Reuse can amortize compilation | Typed captured graph, shape propagation, cache identity, deduplication, bounded eviction and compile failure tests |
| 5 · switching | Capacity can change without replay | Exercise every derived boundary, prompt jumps, distinct batches and sessions, masks, positions, OOM, fallback and switching peaks |
| 6 · blocks | Stable reduction permits independent KV partitions | GQA, causal tails and extreme logits against dense attention, paged growth, then parallel devices including merge overhead |
| 7 · scheduler | Some shapes benefit from measured choices | Paired independent latency, throughput, memory, energy and balanced comparisons with hysteresis and failure exclusions |
| 8 · MoE | Shared and routed experts may overlap | Real checkpoint, exact routing and reductions, hotness, prefetch, bounded cache and concurrent-vs-serial measurements |
| 9 · optimization | End-to-end gains survive controlled comparisons | Same prompts, seeds, token counts, quantization, batch, cache state and completion fences across viable device subsets and reference engines |
| 10 · delivery | A user can reproduce every claim | Python and CLI walkthrough, JSON, CSV, trace, offline HTML, compatibility and clean checkout checks |

Keep the existing hardware test queue exclusive. Never trim history, weaken tolerances, delete models, clear system caches or count unverified devices toward a milestone. Reassess storage before each model or build. Commit only small measurements and reproducible code.
